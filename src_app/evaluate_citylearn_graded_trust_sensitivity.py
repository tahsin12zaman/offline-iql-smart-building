"""Exploratory sensitivity sweep for a graded CityLearn trust margin.

Reuses the saved single-policy fixed/guarded baselines; evaluates only the
new graded controller for each gain/cap combination. This is not a
held-out test and does not by itself justify replacing the fixed method.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from evaluate_citylearn_guarded_v2 import load_iql_model
from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    SCENARIOS,
    load_trust_reference,
)
from evaluate_citylearn_solar_forecast_shift import DEFAULT_BIASES
from evaluate_citylearn_graded_trust import evaluate_controller

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "results" / "citylearn_graded_trust_summary.csv"
DEFAULT_RUNS = ROOT / "results" / "citylearn_graded_trust_sensitivity_runs.csv"
DEFAULT_AGGREGATE = ROOT / "results" / "citylearn_graded_trust_sensitivity_aggregate.csv"


def conditions():
    for label, shift_c, schema in SCENARIOS:
        if shift_c == 0:
            continue
        yield {
            "shift_family": "thermal",
            "condition": label,
            "severity_value": abs(float(shift_c)),
            "schema": schema,
            "forecast_bias": None,
        }

    nominal_schema = SCENARIOS[0][2]
    for bias in DEFAULT_BIASES:
        if np.isclose(bias, 0.0):
            continue
        yield {
            "shift_family": "solar_forecast",
            "condition": f"{100 * bias:+.0f}%",
            "severity_value": abs(float(bias)),
            "schema": nominal_schema,
            "forecast_bias": float(bias),
        }


def matching_baseline(df, experiment, key):
    matching = df.loc[
        (df["shift_family"] == experiment["shift_family"])
        & (df["condition"] == experiment["condition"])
        & (df["controller_key"] == key)
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one {key} baseline for "
            f"{experiment['shift_family']} / {experiment['condition']}; "
            f"found {len(matching)}"
        )
    return matching.iloc[0]


def percent_change(new, old):
    return float(100.0 * (new / old - 1.0)) if old else float("nan")


def percent_reduction(new, old):
    return float(100.0 * (old - new) / old) if old else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gains", nargs="+", type=float, default=[3.0, 5.0, 7.0])
    parser.add_argument("--caps", nargs="+", type=float, default=[0.50, 0.75])
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--runs-out", default=str(DEFAULT_RUNS))
    parser.add_argument("--aggregate-out", default=str(DEFAULT_AGGREGATE))
    args = parser.parse_args()

    if any(v <= 0 for v in args.gains + args.caps):
        parser.error("Gains and caps must all be positive.")

    baseline_path = Path(args.baseline)
    if not baseline_path.exists():
        parser.error(f"Run evaluate_citylearn_graded_trust.py first: {baseline_path}")

    baseline = pd.read_csv(baseline_path)
    experiments = list(conditions())
    if len(experiments) != 9:
        raise RuntimeError(f"Expected 9 shifted conditions, found {len(experiments)}")

    time_mean, safe_time_std, active_mask, threshold = load_trust_reference(
        args.reference, "p99"
    )
    with np.load(args.reference, allow_pickle=True) as ref:
        global_std = ref["global_std"].astype(np.float32)

    algo = load_iql_model(args.data, args.model)
    rows = []

    for gain in args.gains:
        for cap in args.caps:
            print(f"\n=== gain={gain:g}, cap={cap:g} C ===", flush=True)
            for exp in experiments:
                graded = evaluate_controller(
                    algo=algo,
                    schema=exp["schema"],
                    shift_family=exp["shift_family"],
                    condition=exp["condition"],
                    severity_value=exp["severity_value"],
                    forecast_bias=exp["forecast_bias"],
                    controller="graded_trust",
                    max_steps=args.max_steps,
                    time_mean=time_mean,
                    safe_time_std=safe_time_std,
                    global_std=global_std,
                    active_mask=active_mask,
                    ood_threshold=threshold,
                    fixed_margin=0.50,
                    severity_gain=gain,
                    max_graded_margin=cap,
                )
                fixed = matching_baseline(baseline, exp, "fixed_trust")
                guarded = matching_baseline(baseline, exp, "guarded")

                gc = float(graded["worst_building_combined_discomfort"])
                fc = float(fixed["worst_building_combined_discomfort"])
                bc = float(guarded["worst_building_combined_discomfort"])
                ge = float(graded["net_electricity_consumption"])
                fe = float(fixed["net_electricity_consumption"])
                be = float(guarded["net_electricity_consumption"])

                row = {
                    "severity_gain": gain,
                    "max_graded_margin": cap,
                    "shift_family": exp["shift_family"],
                    "condition": exp["condition"],
                    "mean_margin_c": graded["mean_risk_margin_low_trust"],
                    "graded_combined": gc,
                    "fixed_combined": fc,
                    "guarded_combined": bc,
                    "comfort_reduction_vs_fixed_pct": percent_reduction(gc, fc),
                    "comfort_reduction_vs_guarded_pct": percent_reduction(gc, bc),
                    "graded_energy": ge,
                    "fixed_energy": fe,
                    "guarded_energy": be,
                    "energy_change_vs_fixed_pct": percent_change(ge, fe),
                    "energy_change_vs_guarded_pct": percent_change(ge, be),
                    "reward_change_vs_fixed": float(graded["reward"] - fixed["reward"]),
                    "intervention_change_vs_fixed": int(
                        graded["intervention_count"] - fixed["intervention_count"]
                    ),
                    "dominated_by_fixed": (
                        gc >= fc - 1e-9 and ge >= fe - 1e-9
                        and (gc > fc + 1e-9 or ge > fe + 1e-9)
                    ),
                }
                rows.append(row)
                print(
                    f"  {exp['shift_family']} {exp['condition']}: "
                    f"comfort {row['comfort_reduction_vs_fixed_pct']:+.2f}% / "
                    f"energy {row['energy_change_vs_fixed_pct']:+.2f}% vs fixed",
                    flush=True,
                )

    runs = pd.DataFrame(rows)
    aggregate_rows = []
    for (gain, cap), group in runs.groupby(
        ["severity_gain", "max_graded_margin"], sort=False
    ):
        aggregate_rows.append({
            "severity_gain": gain,
            "max_graded_margin": cap,
            "n_shifted_conditions": len(group),
            "comfort_improved_count": int((group["comfort_reduction_vs_fixed_pct"] > 0).sum()),
            "dominated_by_fixed_count": int(group["dominated_by_fixed"].sum()),
            "mean_comfort_reduction_vs_fixed_pct": group[
                "comfort_reduction_vs_fixed_pct"
            ].mean(),
            "min_comfort_reduction_vs_fixed_pct": group[
                "comfort_reduction_vs_fixed_pct"
            ].min(),
            "mean_energy_change_vs_fixed_pct": group[
                "energy_change_vs_fixed_pct"
            ].mean(),
            "max_energy_change_vs_fixed_pct": group[
                "energy_change_vs_fixed_pct"
            ].max(),
            "mean_reward_change_vs_fixed": group["reward_change_vs_fixed"].mean(),
        })

    aggregate = pd.DataFrame(aggregate_rows)
    for destination, frame in [
        (Path(args.runs_out), runs),
        (Path(args.aggregate_out), aggregate),
    ]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False)

    print("\nEXPLORATORY GAIN/CAP SENSITIVITY")
    print(aggregate.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nThis sweep reuses the same evaluated shifts; results are NOT held-out validation.")
    print(f"Saved runs: {args.runs_out}")
    print(f"Saved aggregate: {args.aggregate_out}")


if __name__ == "__main__":
    main()
