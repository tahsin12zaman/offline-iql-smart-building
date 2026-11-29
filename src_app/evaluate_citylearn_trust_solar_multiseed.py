from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import t


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_APP = PROJECT_ROOT / "src_app"

if str(SRC_APP) not in sys.path:
    sys.path.insert(
        0,
        str(SRC_APP),
    )


from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
)

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_REFERENCE,
    load_trust_reference,
)

from evaluate_citylearn_trust_solar_forecast import (
    DEFAULT_SCHEMA,
    BIASES,
    CONTROLLERS,
    DISPLAY_NAMES,
    evaluate_controller,
)


DEFAULT_ENSEMBLE_DIR = (
    PROJECT_ROOT
    / "results"
    / "trust_ensemble"
)

DEFAULT_RUNS_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_multiseed_runs.csv"
)

DEFAULT_AGGREGATE_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_multiseed_aggregate.csv"
)

DEFAULT_DELTAS_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_multiseed_deltas.csv"
)

DEFAULT_DELTA_AGGREGATE_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_multiseed_delta_aggregate.csv"
)


def percent_change(
    new_value,
    baseline_value,
):
    if baseline_value == 0.0:
        return float("nan")

    return (
        100.0
        * (
            new_value
            / baseline_value
            - 1.0
        )
    )


def percent_reduction(
    new_value,
    baseline_value,
):
    if baseline_value == 0.0:
        return float("nan")

    return (
        100.0
        * (
            baseline_value
            - new_value
        )
        / baseline_value
    )


def ci95_halfwidth(
    values,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n < 2:
        return float("nan")

    std = np.std(
        values,
        ddof=1,
    )

    sem = (
        std
        / np.sqrt(n)
    )

    critical = t.ppf(
        0.975,
        df=n - 1,
    )

    return float(
        critical * sem
    )


def aggregate_runs(
    runs,
):
    metric_columns = [
        "reward",
        "net_electricity_consumption",
        "electricity_cost",
        "carbon_emission",
        "peak_net_electricity",
        "worst_building_overheating_discomfort",
        "worst_building_overcooling_discomfort",
        "worst_building_combined_discomfort",
        "mean_ood_score",
        "low_trust_fraction",
        "intervention_count",
    ]

    rows = []

    grouped = runs.groupby(
        [
            "forecast_bias",
            "forecast_scale",
            "controller",
            "controller_key",
        ],
        sort=False,
    )

    for keys, group in grouped:
        (
            forecast_bias,
            forecast_scale,
            controller,
            controller_key,
        ) = keys

        row = {
            "forecast_bias":
                forecast_bias,

            "forecast_scale":
                forecast_scale,

            "controller":
                controller,

            "controller_key":
                controller_key,

            "n_seeds":
                int(
                    group[
                        "seed"
                    ].nunique()
                ),
        }

        for metric in (
            metric_columns
        ):
            values = group[
                metric
            ].to_numpy(
                dtype=float
            )

            row[
                f"{metric}_mean"
            ] = float(
                np.mean(values)
            )

            row[
                f"{metric}_std"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

            row[
                f"{metric}_ci95_halfwidth"
            ] = ci95_halfwidth(
                values
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_seed_deltas(
    runs,
):
    rows = []

    grouped = runs.groupby(
        [
            "seed",
            "forecast_bias",
            "forecast_scale",
        ],
        sort=False,
    )

    for keys, group in grouped:
        (
            seed,
            forecast_bias,
            forecast_scale,
        ) = keys

        guarded_rows = group[
            group[
                "controller_key"
            ]
            == "guarded"
        ]

        trust_rows = group[
            group[
                "controller_key"
            ]
            == "trust_aware_guarded"
        ]

        if (
            len(guarded_rows) != 1
            or len(trust_rows) != 1
        ):
            raise RuntimeError(
                "Expected exactly one "
                "guarded and one trust-aware "
                "row for "
                f"seed={seed}, "
                f"bias={forecast_bias}"
            )

        guarded = (
            guarded_rows.iloc[0]
        )

        trust = (
            trust_rows.iloc[0]
        )

        guarded_combined = float(
            guarded[
                "worst_building_combined_discomfort"
            ]
        )

        trust_combined = float(
            trust[
                "worst_building_combined_discomfort"
            ]
        )

        guarded_overheating = float(
            guarded[
                "worst_building_overheating_discomfort"
            ]
        )

        trust_overheating = float(
            trust[
                "worst_building_overheating_discomfort"
            ]
        )

        guarded_energy = float(
            guarded[
                "net_electricity_consumption"
            ]
        )

        trust_energy = float(
            trust[
                "net_electricity_consumption"
            ]
        )

        guarded_cost = float(
            guarded[
                "electricity_cost"
            ]
        )

        trust_cost = float(
            trust[
                "electricity_cost"
            ]
        )

        guarded_carbon = float(
            guarded[
                "carbon_emission"
            ]
        )

        trust_carbon = float(
            trust[
                "carbon_emission"
            ]
        )

        guarded_reward = float(
            guarded[
                "reward"
            ]
        )

        trust_reward = float(
            trust[
                "reward"
            ]
        )

        rows.append({
            "seed":
                seed,

            "forecast_bias":
                forecast_bias,

            "forecast_scale":
                forecast_scale,

            "guarded_combined_discomfort":
                guarded_combined,

            "trust_combined_discomfort":
                trust_combined,

            "combined_discomfort_reduction_pct":
                percent_reduction(
                    trust_combined,
                    guarded_combined,
                ),

            "guarded_overheating":
                guarded_overheating,

            "trust_overheating":
                trust_overheating,

            "overheating_reduction_pct":
                percent_reduction(
                    trust_overheating,
                    guarded_overheating,
                ),

            "guarded_energy":
                guarded_energy,

            "trust_energy":
                trust_energy,

            "energy_change_pct":
                percent_change(
                    trust_energy,
                    guarded_energy,
                ),

            "guarded_cost":
                guarded_cost,

            "trust_cost":
                trust_cost,

            "cost_change_pct":
                percent_change(
                    trust_cost,
                    guarded_cost,
                ),

            "guarded_carbon":
                guarded_carbon,

            "trust_carbon":
                trust_carbon,

            "carbon_change_pct":
                percent_change(
                    trust_carbon,
                    guarded_carbon,
                ),

            "guarded_reward":
                guarded_reward,

            "trust_reward":
                trust_reward,

            # Positive = trust-aware reward is better.
            # Negative = trust-aware reward is worse.
            "reward_change":
                (
                    trust_reward
                    - guarded_reward
                ),

            "guarded_interventions":
                int(
                    guarded[
                        "intervention_count"
                    ]
                ),

            "trust_interventions":
                int(
                    trust[
                        "intervention_count"
                    ]
                ),

            "intervention_change":
                int(
                    trust[
                        "intervention_count"
                    ]
                    - guarded[
                        "intervention_count"
                    ]
                ),
        })

    return pd.DataFrame(
        rows
    )


def aggregate_deltas(
    deltas,
):
    metric_columns = [
        "combined_discomfort_reduction_pct",
        "overheating_reduction_pct",
        "energy_change_pct",
        "cost_change_pct",
        "carbon_change_pct",
        "reward_change",
        "intervention_change",
    ]

    rows = []

    grouped = deltas.groupby(
        [
            "forecast_bias",
            "forecast_scale",
        ],
        sort=False,
    )

    for keys, group in grouped:
        (
            forecast_bias,
            forecast_scale,
        ) = keys

        row = {
            "forecast_bias":
                forecast_bias,

            "forecast_scale":
                forecast_scale,

            "n_seeds":
                int(
                    group[
                        "seed"
                    ].nunique()
                ),
        }

        for metric in (
            metric_columns
        ):
            values = group[
                metric
            ].to_numpy(
                dtype=float
            )

            row[
                f"{metric}_mean"
            ] = float(
                np.mean(values)
            )

            row[
                f"{metric}_std"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

            row[
                f"{metric}_ci95_halfwidth"
            ] = ci95_halfwidth(
                values
            )

            row[
                f"{metric}_min"
            ] = float(
                np.min(values)
            )

            row[
                f"{metric}_max"
            ] = float(
                np.max(values)
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Five-seed robustness evaluation "
            "of trust-aware CityLearn IQL "
            "under solar-forecast shift."
        )
    )

    parser.add_argument(
        "--data",
        default=str(
            DEFAULT_DATA
        ),
    )

    parser.add_argument(
        "--schema",
        default=str(
            DEFAULT_SCHEMA
        ),
    )

    parser.add_argument(
        "--ensemble-dir",
        default=str(
            DEFAULT_ENSEMBLE_DIR
        ),
    )

    parser.add_argument(
        "--reference",
        default=str(
            DEFAULT_REFERENCE
        ),
    )

    parser.add_argument(
        "--threshold",
        choices=[
            "p95",
            "p99",
        ],
        default="p99",
    )

    parser.add_argument(
        "--risk-margin",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--runs-out",
        default=str(
            DEFAULT_RUNS_OUT
        ),
    )

    parser.add_argument(
        "--aggregate-out",
        default=str(
            DEFAULT_AGGREGATE_OUT
        ),
    )

    parser.add_argument(
        "--deltas-out",
        default=str(
            DEFAULT_DELTAS_OUT
        ),
    )

    parser.add_argument(
        "--delta-aggregate-out",
        default=str(
            DEFAULT_DELTA_AGGREGATE_OUT
        ),
    )

    args = parser.parse_args()

    ensemble_dir = Path(
        args.ensemble_dir
    )

    model_paths = sorted(
        ensemble_dir.glob(
            "citylearn_iql_seed_*.d3"
        )
    )

    if len(model_paths) != 5:
        raise RuntimeError(
            "Expected exactly five "
            "reproducibly seeded models. "
            f"Found {len(model_paths)}: "
            f"{model_paths}"
        )

    (
        time_mean,
        safe_time_std,
        active_mask,
        ood_threshold,
    ) = load_trust_reference(
        args.reference,
        args.threshold,
    )

    print("=" * 80)
    print(
        "SOLAR-FORECAST SHIFT "
        "MULTI-SEED ROBUSTNESS"
    )
    print("=" * 80)

    print(
        f"Threshold:   "
        f"{args.threshold} "
        f"({ood_threshold:.9f})"
    )

    print(
        f"Risk margin: "
        f"{args.risk_margin:.2f}°C"
    )

    print(
        f"Models:      "
        f"{len(model_paths)}"
    )

    print(
        f"Biases:      "
        f"{BIASES}"
    )

    run_rows = []

    for model_path in model_paths:

        seed_text = (
            model_path.stem
            .split(
                "_seed_"
            )[-1]
        )

        seed = int(
            seed_text
        )

        print()
        print("#" * 80)
        print(
            f"SEED {seed}"
        )
        print("#" * 80)

        algo = load_iql_model(
            args.data,
            model_path,
        )

        for bias in BIASES:

            print()
            print(
                "Forecast bias "
                f"{100 * bias:+.0f}%"
            )

            for controller in (
                CONTROLLERS
            ):

                print(
                    "  "
                    + DISPLAY_NAMES[
                        controller
                    ]
                )

                (
                    metrics,
                    _,
                    _,
                ) = evaluate_controller(
                    algo=algo,
                    schema=args.schema,
                    controller=controller,
                    forecast_bias=bias,
                    max_steps=args.max_steps,
                    time_mean=time_mean,
                    safe_time_std=safe_time_std,
                    active_mask=active_mask,
                    ood_threshold=ood_threshold,
                    risk_margin=args.risk_margin,
                )

                metrics[
                    "seed"
                ] = seed

                run_rows.append(
                    metrics
                )

    runs = pd.DataFrame(
        run_rows
    )

    aggregate = aggregate_runs(
        runs
    )

    deltas = build_seed_deltas(
        runs
    )

    delta_aggregate = (
        aggregate_deltas(
            deltas
        )
    )

    runs_path = Path(
        args.runs_out
    )

    aggregate_path = Path(
        args.aggregate_out
    )

    deltas_path = Path(
        args.deltas_out
    )

    delta_aggregate_path = Path(
        args.delta_aggregate_out
    )

    runs_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs.to_csv(
        runs_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    deltas.to_csv(
        deltas_path,
        index=False,
    )

    delta_aggregate.to_csv(
        delta_aggregate_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "TRUST-AWARE VS FIXED-GUARDRAIL "
        "SOLAR MULTI-SEED DELTAS"
    )
    print("=" * 80)

    columns = [
        "forecast_bias",
        "n_seeds",

        "combined_discomfort_reduction_pct_mean",
        "combined_discomfort_reduction_pct_std",
        "combined_discomfort_reduction_pct_ci95_halfwidth",

        "energy_change_pct_mean",
        "energy_change_pct_std",
        "energy_change_pct_ci95_halfwidth",

        "reward_change_mean",
        "reward_change_std",
        "reward_change_ci95_halfwidth",

        "intervention_change_mean",
    ]

    print(
        delta_aggregate[
            columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print("=" * 80)
    print("SAVED")
    print("=" * 80)

    print(
        f"Runs:            "
        f"{runs_path}"
    )

    print(
        f"Aggregate:       "
        f"{aggregate_path}"
    )

    print(
        f"Seed deltas:     "
        f"{deltas_path}"
    )

    print(
        "Delta aggregate: "
        f"{delta_aggregate_path}"
    )


if __name__ == "__main__":
    main()