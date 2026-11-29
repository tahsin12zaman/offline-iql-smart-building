"""Matched non-OOD proactive-cooling baseline for CityLearn offline IQL.

Research question
-----------------
Does an OOD condition improve control beyond a simple temperature-triggered
heuristic that uses exactly the same IQL policy, comfort state, BasicRBC
cooling fallback, and preemptive risk margin?

Compared controllers
--------------------
  guarded:                RBC cooling if a hard comfort violation occurs.
  proactive_no_ood:       RBC cooling on hard violation OR (occupied and
                          indoor T > upper comfort boundary - risk margin).
  trust_aware_guarded:    RBC cooling on hard violation OR (low trust AND
                          occupied and T > upper boundary - risk margin).

The heuristic does not need the detector/reference for its decisions. We
reuse the project's existing rollout implementation to avoid drift in
reward, comfort, timing and fallback semantics. For the heuristic ONLY, a
scoped function patch supplies a constant OOD score of zero (because the
existing evaluator unconditionally calculates it), and substitutes the
no-OOD trigger. Other controllers are entirely unpatched.

All controllers use simulator-reported completed thermal state; this is an
oracle-assisted comfort-guardrail simulation, not physical deployment.

This file is intended to live in src_app/. No existing source files are
modified, and the output filenames are unique to this ablation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENSEMBLE = ROOT / "results" / "trust_ensemble"
PREFIX = ROOT / "results" / "citylearn_non_ood_proactive"
LABELS = {
    "guarded": "Comfort-Guarded IQL",
    "proactive_no_ood": "Proactive Cooling (No OOD)",
    "trust_aware_guarded": "Trust-Aware + Guardrail",
}
COMPARISON_BASELINES = ("guarded", "proactive_no_ood")
MEASURES = (
    "worst_building_combined_discomfort",
    "worst_building_overheating_discomfort",
    "worst_building_overcooling_discomfort",
    "net_electricity_consumption",
    "electricity_cost",
    "carbon_emission",
    "reward",
    "intervention_count",
)


def proactive_trigger(controller, low_trust, state, risk_margin):
    """No-OOD matched heuristic: hard violation OR occupied near-upper-band.

    Signature intentionally matches evaluate_citylearn_trust_aware.determine_trigger.
    The ignored `low_trust` argument is required by the existing evaluator.
    """
    if not np.isfinite(risk_margin) or risk_margin < 0:
        raise ValueError("risk_margin must be finite and nonnegative")
    if state is None:
        return False, None

    if bool(state["violation"]):
        return True, "hard_guardrail_violation"

    if float(state["occupant_count"]) <= 0:
        return False, None

    temperature = float(state["indoor_temperature"])
    upper = float(state["upper_comfort_boundary"])
    if not np.isfinite(temperature) or not np.isfinite(upper):
        raise ValueError("Non-finite completed thermal state")

    if temperature > upper - risk_margin:
        return True, "proactive_thermal_risk_no_ood"
    return False, None


def _zero_ood_score(*_args, **_kwargs):
    """Disable OOD computations for the non-OOD baseline ONLY."""
    return 0.0


def evaluate_one(
    trust_module, *, algo, schema, scenario, shift_c, controller,
    max_steps, time_mean, safe_time_std, active_mask, ood_threshold,
    threshold_name, risk_margin,
):
    """Use the exact existing CityLearn evaluation loop and RBC action mapping."""
    if controller not in LABELS:
        raise ValueError(f"Unknown controller: {controller}")

    arguments = dict(
        algo=algo, schema=schema, scenario=scenario, shift_c=shift_c,
        controller=("trust_aware_guarded" if controller == "proactive_no_ood"
                    else controller),
        max_steps=max_steps, time_mean=time_mean, safe_time_std=safe_time_std,
        active_mask=active_mask, ood_threshold=ood_threshold,
        threshold_name=threshold_name, risk_margin=risk_margin,
    )

    if controller == "proactive_no_ood":
        # The evaluator's OOD score is unconditional. Zero it out so the
        # heuristic cannot use OOD, and replace ONLY the decision function.
        with (
            patch.object(trust_module, "calculate_ood_score", _zero_ood_score),
            patch.object(trust_module, "determine_trigger", proactive_trigger),
        ):
            metrics, events, trace = trust_module.evaluate_controller(**arguments)
        if int(metrics["low_trust_steps"]) != 0:
            raise AssertionError("Non-OOD baseline unexpectedly used low trust")
    else:
        metrics, events, trace = trust_module.evaluate_controller(**arguments)

    # Keep saved output identifiers accurate (the heuristic internally uses
    # the existing `trust_aware_guarded` rollout branch for action mapping).
    metrics["controller_key"] = controller
    metrics["controller"] = LABELS[controller]
    for row in (*events, *trace):
        row["controller_key"] = controller
        row["controller"] = LABELS[controller]

    if len(trace) != int(metrics["steps"]):
        raise AssertionError("Trace length disagrees with number of control steps")
    if len(events) != int(metrics["intervention_count"]):
        raise AssertionError("Event count disagrees with intervention count")
    if sum(int(row["interventions"]) for row in trace) != len(events):
        raise AssertionError("Trace intervention count disagrees with events")
    if controller == "proactive_no_ood":
        if any(bool(row["low_trust"]) for row in trace):
            raise AssertionError("Heuristic trace contains OOD alarms")
        if any(row["reason"] not in (
            "hard_guardrail_violation", "proactive_thermal_risk_no_ood"
        ) for row in events):
            raise AssertionError("Unexpected heuristic intervention reason")

        # The zero OOD score is an internal compatibility stub, NOT a measured
        # confidence estimate. Publish missing/not-applicable detector fields.
        metrics["ood_threshold_type"] = "not_used"
        metrics["ood_threshold"] = float("nan")
        metrics["low_trust_fraction"] = float("nan")
        for row in (*events, *trace):
            row["ood_score"] = float("nan")
            row["ood_threshold"] = float("nan")
            row["low_trust"] = None

    return metrics, events, trace


def relative_change(new, old):
    if abs(float(old)) < 1e-12:
        return float("nan")
    return 100.0 * (float(new) / float(old) - 1.0)


def reduction(new, old):
    if abs(float(old)) < 1e-12:
        return float("nan")
    return 100.0 * (float(old) - float(new)) / float(old)


def paired_comparisons(runs):
    """Every candidate/baseline pair is matched by scenario and IQL seed."""
    keys = ("seed", "scenario", "shift_c")
    output = []
    for group_key, group in runs.groupby(list(keys), sort=False):
        keyed = {k: part for k, part in group.set_index("controller_key").iterrows()}
        if len(group) != len(LABELS) or set(keyed) != set(LABELS):
            raise AssertionError(f"Missing or duplicate controllers: {group_key}")

        candidate = keyed["trust_aware_guarded"]
        for baseline_name in COMPARISON_BASELINES:
            baseline = keyed[baseline_name]
            row = dict(zip(keys, group_key))
            row.update({
                "candidate": "trust_aware_guarded",
                "baseline": baseline_name,
                "combined_discomfort_reduction_pct": reduction(
                    candidate["worst_building_combined_discomfort"],
                    baseline["worst_building_combined_discomfort"],
                ),
                "overheating_reduction_pct": reduction(
                    candidate["worst_building_overheating_discomfort"],
                    baseline["worst_building_overheating_discomfort"],
                ),
                "energy_change_pct": relative_change(
                    candidate["net_electricity_consumption"],
                    baseline["net_electricity_consumption"],
                ),
                "cost_change_pct": relative_change(
                    candidate["electricity_cost"], baseline["electricity_cost"]
                ),
                "carbon_change_pct": relative_change(
                    candidate["carbon_emission"], baseline["carbon_emission"]
                ),
                "reward_change": float(candidate["reward"] - baseline["reward"]),
                "intervention_change": int(candidate["intervention_count"]
                                           - baseline["intervention_count"]),
            })
            for metric in MEASURES:
                row[f"candidate_{metric}"] = candidate[metric]
                row[f"baseline_{metric}"] = baseline[metric]
            output.append(row)
    return pd.DataFrame(output)


def aggregate_paired(pairs):
    columns = [
        "combined_discomfort_reduction_pct", "overheating_reduction_pct",
        "energy_change_pct", "cost_change_pct", "carbon_change_pct",
        "reward_change", "intervention_change",
    ]
    rows = []
    for (scenario, shift, baseline), group in pairs.groupby(
        ["scenario", "shift_c", "baseline"], sort=False
    ):
        row = dict(scenario=scenario, shift_c=shift, baseline=baseline,
                   candidate="trust_aware_guarded", n_seeds=len(group))
        for column in columns:
            values = group[column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if len(finite) != len(values):
                row[column + "_mean"] = float("nan")
                row[column + "_ci95_halfwidth"] = float("nan")
                continue
            row[column + "_mean"] = float(finite.mean())
            row[column + "_ci95_halfwidth"] = (
                float(student_t.ppf(0.975, len(finite)-1)
                      * finite.std(ddof=1) / np.sqrt(len(finite)))
                if len(finite) >= 2 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    # Import heavy CityLearn / d3rlpy dependencies only when actually running.
    # Pure baseline rule/aggregation functions can be tested independently.
    from evaluate_citylearn_guarded_v2 import load_iql_model
    import evaluate_citylearn_trust_aware as trust

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=trust.DEFAULT_DATA)
    parser.add_argument("--ensemble-dir", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--reference", type=Path, default=trust.DEFAULT_REFERENCE)
    parser.add_argument("--threshold", choices=("p95", "p99"), default="p99")
    parser.add_argument("--risk-margin", type=float, default=0.50)
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--scenarios", nargs="+",
                        choices=[scenario[0] for scenario in trust.SCENARIOS],
                        default=[scenario[0] for scenario in trust.SCENARIOS])
    parser.add_argument("--output-prefix", type=Path, default=PREFIX)
    args = parser.parse_args()

    if not 1 <= args.max_steps <= 719:
        parser.error("--max-steps must be between 1 and 719")
    if not np.isfinite(args.risk_margin) or args.risk_margin < 0:
        parser.error("--risk-margin must be finite and nonnegative")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct IQL seeds")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Provide distinct scenario names")

    for scenario, _shift, schema in trust.SCENARIOS:
        if scenario in args.scenarios and not Path(schema).is_file():
            raise FileNotFoundError(f"Scenario {scenario} is missing: {schema}")

    time_mean, safe_std, mask, ood_threshold = trust.load_trust_reference(
        args.reference, args.threshold,
    )
    print("=" * 86)
    print("NON-OOD PROACTIVE COOLING ABLATION — MATCHED THERMAL BASELINE")
    print("=" * 86)
    print("Matched margin:", args.risk_margin, "°C")
    print("OOD threshold for trust-aware controller:", args.threshold, ood_threshold)
    print("No-OOD baseline ignores OOD scores entirely.")
    print("Same CityLearn schema, IQL seed, thermal state, and BasicRBC cooling fallback.")

    run_rows, event_rows = [], []
    for seed in args.seeds:
        model_path = args.ensemble_dir / f"citylearn_iql_seed_{seed}.d3"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        algo = load_iql_model(args.data, model_path)
        for scenario, shift, schema in trust.SCENARIOS:
            if scenario not in args.scenarios:
                continue
            for controller in LABELS:
                print(f"seed={seed} scenario={scenario} controller={controller}", flush=True)
                metrics, events, _trace = evaluate_one(
                    trust, algo=algo, schema=schema, scenario=scenario,
                    shift_c=shift, controller=controller, max_steps=args.max_steps,
                    time_mean=time_mean, safe_time_std=safe_std,
                    active_mask=mask, ood_threshold=ood_threshold,
                    threshold_name=args.threshold, risk_margin=args.risk_margin,
                )
                metrics["seed"] = seed
                metrics["model_path"] = str(model_path)
                metrics["schema_path"] = str(schema)
                metrics["reference_path"] = (
                    "not_used" if controller == "proactive_no_ood"
                    else str(args.reference)
                )
                metrics["heuristic_rule"] = (
                    "violation OR (occupied AND T > upper - margin)"
                    if controller == "proactive_no_ood" else "not_applicable"
                )
                run_rows.append(metrics)
                for event in events:
                    event_rows.append({"seed": seed, **event})

    runs = pd.DataFrame(run_rows)
    pairs = paired_comparisons(runs)
    aggregate = aggregate_paired(pairs)
    expected_runs = len(args.seeds) * len(args.scenarios) * len(LABELS)
    if len(runs) != expected_runs:
        raise AssertionError(f"Expected {expected_runs} runs, got {len(runs)}")

    # Do not overwrite the existing trust, thermal, solar, or shared-noise files.
    paths = {
        "runs": Path(str(args.output_prefix) + "_runs.csv"),
        "pairs": Path(str(args.output_prefix) + "_paired.csv"),
        "aggregate": Path(str(args.output_prefix) + "_aggregate.csv"),
        "events": Path(str(args.output_prefix) + "_events.csv"),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(paths["runs"], index=False)
    pairs.to_csv(paths["pairs"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
    pd.DataFrame(event_rows).to_csv(paths["events"], index=False)

    print("\n" + "=" * 86)
    print("TRUST-AWARE VS NON-OOD HEURISTIC (PAIRED FIVE-SEED DELTAS)")
    print("=" * 86)
    important = aggregate[aggregate["baseline"] == "proactive_no_ood"]
    print(important[[
        "scenario", "n_seeds", "combined_discomfort_reduction_pct_mean",
        "combined_discomfort_reduction_pct_ci95_halfwidth",
        "energy_change_pct_mean", "energy_change_pct_ci95_halfwidth",
        "reward_change_mean", "intervention_change_mean",
    ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPositive discomfort reduction means TRUST is more comfortable.")
    print("Negative energy change means TRUST saves electricity vs the heuristic.")
    print("Confidence intervals are paired Student-t intervals over independent IQL seeds.")
    print("\nSaved:")
    for path in paths.values():
        print(" ", path)
    print("\nInterpretation caveat: this is an oracle comfort-state simulation.")
    print("A P99 detector saturated under severe shift may reproduce the heuristic exactly.")


if __name__ == "__main__":
    main()
