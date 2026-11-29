"""Matched OOD-gated vs non-OOD proactive cooling under solar-forecast shift.

Use the SAME solar-forecast perturbations, CityLearn rollout and five trained
IQL policies as existing experiments; change only the trust gate:

  guarded:            hard comfort violation -> RBC cooling
  proactive_no_ood:   hard violation OR occupied near upper boundary -> RBC
  trust_aware_guarded:hard violation OR (OOD AND occupied near boundary) -> RBC

Technical equivalence: for the proactive controller ONLY, replace the OOD
scorer with a *constant above the P99 threshold*. The existing trust-aware
intervention rule therefore reduces to the no-OOD proactive rule. Neither
OOD reference nor detector observation influences heuristic decisions. This
avoids modifying the existing solar evaluator, whose action semantics,
solar-bias generation, reward metrics, and comfort accounting are preserved.

CAUTION: The existing completed-comfort-state guardrail and RBC use clean
simulator information (oracle-assisted), not physical deployment sensing.
Outputs are kept separate from previous solar and noise experiment CSVs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIX = ROOT / "results" / "citylearn_solar_non_ood"
DEFAULT_ENSEMBLE = ROOT / "results" / "trust_ensemble"
CONTROLLERS = ("guarded", "proactive_no_ood", "trust_aware_guarded")
DISPLAY = {
    "guarded": "Comfort-Guarded IQL",
    "proactive_no_ood": "Proactive Cooling (No OOD)",
    "trust_aware_guarded": "Trust-Aware IQL + Guardrail",
}
PAIRED_METRICS = {
    "combined_discomfort_reduction_pct": ("worst_building_combined_discomfort", "reduction"),
    "overheating_reduction_pct": ("worst_building_overheating_discomfort", "reduction"),
    "energy_change_pct": ("net_electricity_consumption", "change"),
    "cost_change_pct": ("electricity_cost", "change"),
    "carbon_change_pct": ("carbon_emission", "change"),
    "reward_change": ("reward", "difference"),
    "intervention_change": ("intervention_count", "difference"),
}
KEYS = ("seed", "shift_family", "condition", "forecast_bias")


def compare(new, old, operation):
    """Compare trust-aware (new) with baseline (old)."""
    new, old = float(new), float(old)
    if operation == "difference":
        return new - old
    if abs(old) < 1e-12:
        return float("nan")
    if operation == "reduction":
        return 100.0 * (old - new) / old
    if operation == "change":
        return 100.0 * (new / old - 1.0)
    raise ValueError(operation)


def _extract_record_rows(value):
    """Conservatively extract event/trace records from an evaluator return.

    The solar evaluator may return diagnostic dictionaries instead of the
    event lists returned by the thermal evaluator. Those dictionaries are NOT
    event records and must not be iterated as if they were.
    """
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, (list, tuple)) and all(
        isinstance(row, Mapping) for row in value
    ):
        return [dict(row) for row in value]
    return []


def evaluate_one(solar, *, algo, schema, forecast_bias, controller, max_steps,
                 time_mean, safe_time_std, active_mask, ood_threshold,
                 risk_margin):
    """Run one rollout with an intervention-only ablation of the OOD gate.

    The existing solar evaluator is not modified. Patching only the OOD score
    for this one rollout forces its low-trust gate TRUE, thus implementing a
    temperature-only proactive heuristic with the same cooling fallback.
    """
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller}")
    if not np.isfinite(ood_threshold):
        raise ValueError("OOD threshold must be finite")
    existing_controller = (
        "trust_aware_guarded" if controller == "proactive_no_ood" else controller
    )
    arguments = dict(
        algo=algo, schema=schema, controller=existing_controller,
        forecast_bias=forecast_bias, max_steps=max_steps,
        time_mean=time_mean, safe_time_std=safe_time_std,
        active_mask=active_mask, ood_threshold=ood_threshold,
        risk_margin=risk_margin,
    )
    if controller == "proactive_no_ood":
        if not callable(getattr(solar, "calculate_ood_score", None)):
            raise RuntimeError("Solar evaluator lacks calculate_ood_score")
        # A fixed constant, not an estimated score. The decision is no longer
        # conditional on observations/features/distribution-shift detection.
        force_on = float(max(0.0, ood_threshold) + 1.0)
        with patch.object(solar, "calculate_ood_score", lambda *_a, **_kw: force_on):
            metrics, events, trace = solar.evaluate_controller(**arguments)
        if int(metrics.get("steps", 0)) < 1:
            raise AssertionError("No simulated steps completed")
        fraction = float(metrics.get("low_trust_fraction", float("nan")))
        if not np.isclose(fraction, 1.0):
            raise AssertionError(
                f"Heuristic forcing failed: expected internal gate=1, got {fraction}"
            )
    else:
        metrics, events, trace = solar.evaluate_controller(**arguments)

    metrics = dict(metrics)
    metrics["controller_key"] = controller
    metrics["controller"] = DISPLAY[controller]
    # The solar evaluator's auxiliary outputs are not guaranteed to be
    # event/trace lists. Ignore unrecognized diagnostic structures rather
    # than accidentally treating dictionary keys as event rows.
    events = _extract_record_rows(events)
    trace = _extract_record_rows(trace)
    for row in (*events, *trace):
        row["controller_key"] = controller
        row["controller"] = DISPLAY[controller]

    if controller == "proactive_no_ood":
        # The forced-on value is a compatibility mechanism, not detector data.
        metrics["low_trust_fraction"] = float("nan")
        metrics["low_trust_steps"] = float("nan")
        metrics["ood_threshold"] = float("nan")
        metrics["ood_threshold_type"] = "not_used"
        metrics["detector_used"] = False
        for row in (*events, *trace):
            for field in ("ood_score", "ood_threshold"):
                if field in row:
                    row[field] = float("nan")
            if "low_trust" in row:
                row["low_trust"] = None
            if row.get("reason") == "low_trust_and_thermal_risk":
                row["reason"] = "proactive_thermal_risk_no_ood"
            elif row.get("reason") in ("low_trust_and_violation", "hard_guardrail_violation"):
                row["reason"] = "hard_guardrail_violation"
    else:
        metrics["detector_used"] = controller == "trust_aware_guarded"
    return metrics, events, trace


def make_pairs(runs):
    """Paired effect sizes at equal IQL seed / environment / solar bias."""
    if runs.empty:
        raise ValueError("Empty run table")
    rows = []
    for key, group in runs.groupby(list(KEYS), sort=False):
        if len(group) != len(CONTROLLERS) or set(group["controller_key"]) != set(CONTROLLERS):
            raise AssertionError(f"Missing or repeated controllers in {key}")
        keyed = group.set_index("controller_key")
        trust = keyed.loc["trust_aware_guarded"]
        for baseline_key in ("proactive_no_ood", "guarded"):
            baseline = keyed.loc[baseline_key]
            record = dict(zip(KEYS, key))
            record.update(candidate="trust_aware_guarded", baseline=baseline_key)
            for label, (field, operation) in PAIRED_METRICS.items():
                record[label] = compare(trust[field], baseline[field], operation)
            record["trust_discomfort"] = float(trust["worst_building_combined_discomfort"])
            record["baseline_discomfort"] = float(baseline["worst_building_combined_discomfort"])
            record["trust_energy"] = float(trust["net_electricity_consumption"])
            record["baseline_energy"] = float(baseline["net_electricity_consumption"])
            record["trust_interventions"] = int(trust["intervention_count"])
            record["baseline_interventions"] = int(baseline["intervention_count"])
            rows.append(record)
    return pd.DataFrame(rows)


def aggregate_pairs(pairs):
    """Unadjusted paired 95% Student-t confidence intervals over IQL seeds."""
    records = []
    group_cols = ["shift_family", "condition", "forecast_bias", "baseline"]
    for key, group in pairs.groupby(group_cols, sort=False):
        result = dict(zip(group_cols, key))
        result["n_seeds"] = int(group["seed"].nunique())
        if len(group) != result["n_seeds"]:
            raise AssertionError(f"Repeated seed in paired group: {key}")
        for metric in PAIRED_METRICS:
            values = group[metric].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                result[metric + "_mean"] = float("nan")
                result[metric + "_ci95_halfwidth"] = float("nan")
                continue
            result[metric + "_mean"] = float(values.mean())
            result[metric + "_ci95_halfwidth"] = (
                float(student_t.ppf(0.975, len(values) - 1)
                      * values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) >= 2 else float("nan")
            )
        records.append(result)
    return pd.DataFrame(records)


def select_scenarios(all_scenarios, requested):
    """Use the same scenario builder as the previous temporal solar study."""
    selected = []
    names = set(requested)
    for family, condition, schema, bias in all_scenarios:
        if family not in ("nominal", "solar_forecast"):
            continue
        if condition in names:
            selected.append((family, condition, schema, bias))
    found = {row[1] for row in selected}
    if found != names:
        raise ValueError(f"Scenarios missing from existing builder: {sorted(names - found)}")
    if len(selected) != len(names):
        raise ValueError("Duplicate scenario conditions in existing builder")
    return selected


def main():
    # Lazy imports make pure rule/aggregation tests run without CityLearn.
    import evaluate_citylearn_trust_solar_forecast as solar
    import evaluate_citylearn_temporal_trust_closedloop as temporal
    from evaluate_citylearn_guarded_v2 import load_iql_model
    from evaluate_citylearn_trust_aware import DEFAULT_DATA, DEFAULT_REFERENCE, load_trust_reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--ensemble-dir", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--threshold", choices=("p95", "p99"), default="p99")
    parser.add_argument("--risk-margin", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--conditions", nargs="+", default=["Original", "-25%", "-10%", "+10%", "+25%"])
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_PREFIX)
    args = parser.parse_args()

    if not 1 <= args.max_steps <= 719:
        parser.error("--max-steps must be between 1 and 719")
    if not np.isfinite(args.risk_margin) or args.risk_margin < 0:
        parser.error("--risk-margin must be finite and nonnegative")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct IQL seeds")
    if not args.conditions or len(set(args.conditions)) != len(args.conditions):
        parser.error("Provide unique scenario conditions")

    scenarios = select_scenarios(temporal.get_scenarios(), args.conditions)
    for family, condition, schema, bias in scenarios:
        if not Path(schema).is_file():
            raise FileNotFoundError(f"Missing {family}/{condition} schema: {schema}")
    time_mean, safe_std, mask, threshold = load_trust_reference(
        args.reference, args.threshold
    )
    print("=" * 96)
    print("SOLAR-FORECAST NON-OOD ABLATION — TRUST-AWARE VS TEMPERATURE HEURISTIC")
    print("=" * 96)
    print("Conditions:", ", ".join(args.conditions))
    print(f"IQL seeds: {args.seeds}; steps: {args.max_steps}; risk margin: {args.risk_margin:.2f} C")
    print(f"Trust detector threshold: {args.threshold}={threshold:.9g}")
    print("The heuristic never calculates an OOD score (gate forced on, then relabeled N/A).")
    print("The existing CityLearn solar evaluator provides the identical shift and fallback.", flush=True)

    runs, events = [], []
    for seed in args.seeds:
        path = args.ensemble_dir / f"citylearn_iql_seed_{seed}.d3"
        if not path.is_file():
            raise FileNotFoundError(path)
        algo = load_iql_model(args.data, path)
        for family, condition, schema, bias in scenarios:
            for controller in CONTROLLERS:
                print(f"seed={seed} {family}/{condition} {controller}", flush=True)
                metrics, local_events, _trace = evaluate_one(
                    solar, algo=algo, schema=schema, forecast_bias=bias,
                    controller=controller, max_steps=args.max_steps,
                    time_mean=time_mean, safe_time_std=safe_std, active_mask=mask,
                    ood_threshold=threshold, risk_margin=args.risk_margin,
                )
                numeric_bias = 0.0 if bias is None else float(bias)
                metrics.update({
                    "seed": seed, "shift_family": family, "condition": condition,
                    "forecast_bias": numeric_bias, "schema": str(schema),
                    "model_path": str(path), "risk_margin_c": args.risk_margin,
                    "trust_threshold_type": (args.threshold if controller == "trust_aware_guarded" else "not_used"),
                    "comfort_guardrail_source": "oracle_simulator_completed_state",
                })
                runs.append(metrics)
                for event in local_events:
                    events.append({"seed": seed, "shift_family": family,
                                   "condition": condition, "forecast_bias": numeric_bias, **event})

    runs_df = pd.DataFrame(runs)
    expected = len(args.seeds) * len(scenarios) * len(CONTROLLERS)
    if len(runs_df) != expected:
        raise AssertionError(f"Expected {expected} rollouts, observed {len(runs_df)}")
    paired = make_pairs(runs_df)
    summary = aggregate_pairs(paired)
    paths = {
        "runs": Path(str(args.output_prefix) + "_runs.csv"),
        "paired": Path(str(args.output_prefix) + "_paired.csv"),
        "aggregate": Path(str(args.output_prefix) + "_aggregate.csv"),
    }
    if events:
        paths["events"] = Path(str(args.output_prefix) + "_events.csv")
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    runs_df.to_csv(paths["runs"], index=False)
    paired.to_csv(paths["paired"], index=False)
    summary.to_csv(paths["aggregate"], index=False)
    if events:
        pd.DataFrame(events).to_csv(paths["events"], index=False)
    else:
        print("Note: Solar evaluator did not return event-level records; "
              "no event CSV was generated.")

    cols = ["condition", "n_seeds", "combined_discomfort_reduction_pct_mean",
            "combined_discomfort_reduction_pct_ci95_halfwidth",
            "energy_change_pct_mean", "energy_change_pct_ci95_halfwidth",
            "reward_change_mean", "intervention_change_mean"]
    print("\n" + "=" * 96)
    print("TRUST-AWARE VS NON-OOD PROACTIVE HEURISTIC — PAIRED 95% CI")
    print("=" * 96)
    print(summary.loc[summary["baseline"] == "proactive_no_ood", cols].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPositive comfort reduction: trust is more comfortable; negative energy change: trust saves energy.")
    print("Intervals are unadjusted paired Student-t 95% CIs across IQL seeds.")
    print("Caveat: Simulator-truth comfort guardrail; same environments/weather trajectories.")
    print("\nSaved:")
    for key, path in paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
