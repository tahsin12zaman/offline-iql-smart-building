#!/usr/bin/env python3
"""Audit existing CityLearn evidence before developing policy-decision trust.

Answers:
- Is the offline dataset suitable for estimating next-step decision risk?
- Are episode histories diverse, or repeated across nominal episodes?
- Do current CSV exports include *all* decisions and subsequent outcomes,
  or only events where an intervention occurred?
- Which existing measurements could support a causal-at-decision-time model?

This is a read-only research diagnostic. It does not retrain models, modify
controller behavior, or overwrite existing experiment artifacts.

Run from the project root:
    python src_app/audit_citylearn_policy_risk_readiness.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "citylearn_logged_multi.npz"
DEFAULT_RESULTS = PROJECT_ROOT / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS / "citylearn_policy_risk_readiness.json"

CHECKED_CSVS = (
    "citylearn_temporal_vs_heuristic_runs.csv",
    "citylearn_temporal_vs_heuristic_paired.csv",
    "citylearn_temporal_vs_heuristic_events.csv",
    "citylearn_trust_aware_trace.csv",
    "citylearn_shared_noisy_observations_runs.csv",
    "citylearn_shared_noisy_observations_aggregate.csv",
    "citylearn_policy_feature_sensitivity.csv",
)
FEATURE_WORDS = ("temperature", "occup", "setpoint", "cooling", "solar", "forecast")
ACTION_WORDS = ("action", "control", "fallback")
OUTCOME_WORDS = ("discomfort", "violation", "comfort", "reward", "energy")


def digest(array: np.ndarray) -> str:
    # Distinguish arrays by shape, dtype and contents.
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()[:16]


def episode_slices(terminals: np.ndarray, count: int):
    t = np.asarray(terminals).reshape(-1).astype(bool)
    if len(t) != count:
        raise ValueError("terminals length does not match observations")
    end_positions = list(np.flatnonzero(t) + 1)
    if not end_positions or end_positions[-1] < count:
        end_positions.append(count)
    starts = [0] + end_positions[:-1]
    return [slice(a, b) for a, b in zip(starts, end_positions) if b > a]


def inspect_dataset(path: Path) -> dict:
    result = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        result["warning"] = "Offline dataset not found; cannot inspect."
        return result

    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        result["keys"] = keys
        result["arrays"] = {}
        for key in keys:
            try:
                array = data[key]
                result["arrays"][key] = {
                    "shape": list(array.shape), "dtype": str(array.dtype)
                }
            except ValueError as exc:
                # Optional object metadata must not require unsafe pickle loading.
                result["arrays"][key] = {
                    "unavailable_without_pickle": str(exc)
                }

        required = ("observations", "actions", "rewards", "terminals")
        missing = [name for name in required if name not in data.files]
        result["missing_core_arrays"] = missing
        if missing:
            result["warning"] = "Cannot audit trajectories: missing core arrays."
            return result

        obs = data["observations"]
        actions = data["actions"]
        rewards = data["rewards"]
        terminals = data["terminals"]

        if obs.ndim != 2 or actions.ndim != 2:
            result["warning"] = "Expected 2D observations and actions."
            return result
        n = len(obs)
        if not (len(actions) == len(rewards) == len(terminals) == n):
            result["warning"] = "Observation/action/reward/terminal row counts differ."
            return result

        result["transitions"] = n
        result["observation_dim"] = obs.shape[1]
        result["action_dim"] = actions.shape[1]
        result["observations_all_finite"] = bool(np.isfinite(obs).all())
        result["actions_all_finite"] = bool(np.isfinite(actions).all())
        result["rewards_all_finite"] = bool(np.isfinite(rewards).all())

        slices = episode_slices(terminals, n)
        lengths = [sl.stop - sl.start for sl in slices]
        fingerprints = [digest(obs[sl]) for sl in slices]
        action_fingerprints = [digest(actions[sl]) for sl in slices]
        result["episodes"] = len(slices)
        result["episode_lengths"] = lengths
        result["unique_observation_trajectories"] = len(set(fingerprints))
        result["unique_action_trajectories"] = len(set(action_fingerprints))
        result["duplicated_observation_trajectories"] = len(slices) - len(set(fingerprints))

        if lengths and len(set(lengths)) == 1 and len(slices) > 1:
            stack = np.stack([obs[sl] for sl in slices]).astype(np.float64)
            per_step_feature_std = stack.std(axis=0)
            result["fraction_near_deterministic_timestep_features"] = float(
                np.mean(per_step_feature_std < 1e-5)
            )
            result["median_timestep_feature_std"] = float(
                np.median(per_step_feature_std)
            )
        else:
            result["fraction_near_deterministic_timestep_features"] = None
            result["median_timestep_feature_std"] = None

    return result


def inspect_csv(path: Path) -> dict:
    result = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return result

    try:
        header = pd.read_csv(path, nrows=0)
        cols = [str(x) for x in header.columns]
        # Count data lines without loading very large event/trace files.
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            count = max(sum(1 for _ in fh) - 1, 0)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    result["rows"] = count
    result["columns"] = cols
    result["time_columns"] = [c for c in cols if (
        c.lower() in ("step", "timestep", "time_step", "time_index", "t")
        or c.lower().endswith("_step")
    )]
    result["risk_feature_columns"] = [
        c for c in cols if any(w in c.lower() for w in FEATURE_WORDS)
    ]
    result["action_columns"] = [
        c for c in cols if any(w in c.lower() for w in ACTION_WORDS)
    ]
    result["outcome_columns"] = [
        c for c in cols if any(w in c.lower() for w in OUTCOME_WORDS)
    ]
    result["potential_per_step_action_and_outcome_fields"] = bool(
        result["time_columns"] and result["action_columns"] and result["outcome_columns"]
    )
    # This is only a structural check; not proof of a valid causal label.
    result["caution"] = (
        "Column presence does not establish that labels are next-step outcomes, "
        "that all decisions are included, or that features are available at decision time."
    )
    return result


def produce_recommendations(dataset: dict, tables: dict) -> list[str]:
    recommendations = []
    if not dataset["exists"]:
        recommendations.append("Locate offline transition data before model development.")
    else:
        if dataset.get("duplicated_observation_trajectories", 0):
            recommendations.append(
                "Check duplicated nominal trajectories before any train/test split; "
                "split by genuinely independent episode/weather/building conditions."
            )
        if dataset.get("fraction_near_deterministic_timestep_features") is not None:
            frac = dataset["fraction_near_deterministic_timestep_features"]
            if frac > 0.8:
                recommendations.append(
                    "Most time-aligned feature values are nearly fixed across episodes; "
                    "avoid treating nominal episode IDs as independent environments."
                )
        recommendations.append(
            "Offline transitions contain rewards but do not automatically provide "
            "counterfactual comfort outcomes for an unexecuted fallback action."
        )

    files_with_possible_records = [
        name for name, result in tables.items()
        if result.get("potential_per_step_action_and_outcome_fields")
    ]
    if not files_with_possible_records:
        recommendations.append(
            "Current inspected exports do not clearly contain a full per-decision "
            "observation + proposed action + next-step comfort label table. "
            "Build an explicit trace collector before training a risk estimator."
        )
    else:
        recommendations.append(
            "Inspect potential per-step files for complete coverage and causal "
            "next-step labels: " + ", ".join(files_with_possible_records)
        )
    recommendations.append(
        "Before fitting any risk model: define target (next-step comfort violation), "
        "allowed current-time features, held-out shift episodes, and a matched "
        "non-OOD heuristic baseline."
    )
    recommendations.append(
        "Do not train/tune on the same shifted scenarios used for the final "
        "trust-vs-heuristic comparison."
    )
    return recommendations


def audit(dataset_path: Path, results_dir: Path) -> dict:
    dataset = inspect_dataset(dataset_path)
    tables = {
        name: inspect_csv(results_dir / name)
        for name in CHECKED_CSVS
    }
    return {
        "purpose": "policy-decision-risk-data-readiness",
        "status": "diagnostic_only",
        "dataset": dataset,
        "results_tables": tables,
        "recommendations": produce_recommendations(dataset, tables),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit(args.dataset, args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
                           encoding="utf-8")
    print("=" * 76)
    print("CITYLEARN POLICY-DECISION RISK: DATA READINESS AUDIT")
    print("=" * 76)
    data = report["dataset"]
    print("Offline dataset:", data["path"])
    if data["exists"]:
        print("Transitions:", data.get("transitions", "unavailable"))
        print("Episodes:", data.get("episodes", "unavailable"))
        print("Unique observation trajectories:",
              data.get("unique_observation_trajectories", "unavailable"))
        print("Exact duplicate observation trajectories:",
              data.get("duplicated_observation_trajectories", "unavailable"))
    else:
        print("Dataset missing")
    print("\nExisting evidence:")
    for name, info in report["results_tables"].items():
        if not info["exists"]:
            print("  MISSING ", name)
        else:
            print(f"  {'FOUND':7} {name} ({info.get('rows', '?')} rows)")
            print("    action fields:", ", ".join(info.get("action_columns", [])) or "none")
            print("    outcome fields:", ", ".join(info.get("outcome_columns", [])) or "none")
    print("\nRECOMMENDED NEXT DEVELOPMENT")
    for i, entry in enumerate(report["recommendations"], start=1):
        print(f"{i}. {entry}")
    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
