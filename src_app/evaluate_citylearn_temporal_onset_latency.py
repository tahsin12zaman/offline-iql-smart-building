"""Evaluate onset detection latency of noise-aware causal OOD averages.

A persistent solar forecast bias is introduced at a known timestep. The
pre-recorded nominal IQL trajectory is left unchanged: this is a *detector*
benchmark, not a closed-loop control experiment. Synthetic noise affects only
the detector. Calibration and testing use distinct random realizations.

Use only as exploratory evidence for the original CityLearn weather trajectory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src_app", ROOT / "external" / "CityLearn"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from evaluate_citylearn_guarded_v2 import load_iql_model
from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_REFERENCE, SCENARIOS,
    load_trust_reference,
)
from evaluate_citylearn_noise_aware_ood import (
    NOISE_PROFILES, collect_policy_observations, feature_groups,
    score_trajectory, seeded_noise,
)

WINDOWS = (1, 6, 24)
ONSET_TIMESTEPS = (180, 360, 540)
SOLAR_BIASES = (-0.25, -0.10, -0.05, 0.05, 0.10, 0.25)
EVALUATION_HORIZON = 96


def causal_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean over the current and at most window-1 prior scores."""
    if window < 1:
        raise ValueError("Window must be positive")
    scores = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite score")
    cs = np.concatenate(([0.0], np.cumsum(scores, dtype=np.float64)))
    end = np.arange(1, len(scores) + 1)
    start = np.maximum(end - window, 0)
    return (cs[end] - cs[start]) / (end - start)


def with_solar_bias_onset(
    clean: np.ndarray, solar_indices: list[int], onset: int, bias: float,
) -> np.ndarray:
    """Alter only forecast features at t >= onset; keep pre-onset exact."""
    if not (0 <= onset < len(clean)):
        raise ValueError("Invalid onset")
    if bias < -1.0:
        raise ValueError("Solar bias cannot be below -100%")
    shifted = clean.copy()
    shifted[onset:, solar_indices] *= np.float32(1.0 + bias)
    return shifted


def first_true_offset(mask: np.ndarray) -> float:
    found = np.flatnonzero(mask)
    return float(found[0]) if len(found) else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--calibration-replicates", type=int, default=20)
    parser.add_argument("--test-replicates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument(
        "--events-out", type=Path,
        default=ROOT / "results" / "citylearn_temporal_onset_events.csv",
    )
    parser.add_argument(
        "--summary-out", type=Path,
        default=ROOT / "results" / "citylearn_temporal_onset_summary.csv",
    )
    args = parser.parse_args()

    if args.calibration_replicates < 2 or args.test_replicates < 1:
        parser.error("At least 2 calibration replicates and 1 test replicate required")

    # Minimal tests of causality: extending a series must not affect its prefix.
    probe = np.array([2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(causal_rolling_mean(probe, 2), [2, 3, 5, 7])
    np.testing.assert_allclose(
        causal_rolling_mean(probe, 3)[:3],
        causal_rolling_mean(probe[:3], 3),
    )

    time_mean, safe_std, mask, _ = load_trust_reference(args.reference, "p99")
    algo = load_iql_model(args.data, args.model)
    clean, names = collect_policy_observations(
        algo, SCENARIOS[0][2], None, 719,
    )
    if len(clean) != 719:
        raise RuntimeError(f"Expected 719 nominal timesteps; received {len(clean)}")
    groups = feature_groups(names)
    solar_indices = groups[2]
    print("\nTEMPORAL OOD: WITHIN-EPISODE SOLAR SHIFT ONSET", flush=True)
    print(f"Solar indices: {solar_indices}")
    print(f"Onsets: {ONSET_TIMESTEPS}; evaluation horizon: {EVALUATION_HORIZON}")
    print(f"Biases: {SOLAR_BIASES}")
    print(f"Windows: {WINDOWS}")
    print("The IQL policy uses the unmodified original trajectory.")

    events = []
    for profile_id, (profile_name, profile) in enumerate(NOISE_PROFILES.items()):
        calibration_rolls = []
        for rep in range(args.calibration_replicates):
            noisy = seeded_noise(
                clean, groups, profile,
                seed=args.seed, profile_id=profile_id,
                partition_id=0, replicate=rep,
            )
            calibration_rolls.append(
                score_trajectory(noisy, time_mean, safe_std, mask)
            )

        thresholds = {
            window: float(np.quantile(np.concatenate([
                causal_rolling_mean(scores, window)
                for scores in calibration_rolls
            ]), 0.99))
            for window in WINDOWS
        }
        print(f"\n{profile_name} profile thresholds: {thresholds}", flush=True)

        # Cache each replicate's noise-applied nominal trajectory and scores.
        nominal_test_scores = {}
        for rep in range(args.test_replicates):
            noisy = seeded_noise(
                clean, groups, profile,
                seed=args.seed, profile_id=profile_id,
                partition_id=1, replicate=rep,
            )
            nominal_test_scores[rep] = score_trajectory(
                noisy, time_mean, safe_std, mask,
            )

        for bias in SOLAR_BIASES:
            for onset in ONSET_TIMESTEPS:
                shifted = with_solar_bias_onset(clean, solar_indices, onset, bias)
                np.testing.assert_array_equal(shifted[:onset], clean[:onset])
                horizon_end = min(onset + EVALUATION_HORIZON, len(clean))
                if horizon_end - onset != EVALUATION_HORIZON:
                    raise RuntimeError("Not enough remaining timesteps for evaluation")

                for rep in range(args.test_replicates):
                    # Reuse exact noise RNG stream, so before onset both
                    # inputs and measurement errors match the nominal pair.
                    noisy_shifted = seeded_noise(
                        shifted, groups, profile,
                        seed=args.seed, profile_id=profile_id,
                        partition_id=1, replicate=rep,
                    )
                    shifted_scores = score_trajectory(
                        noisy_shifted, time_mean, safe_std, mask,
                    )
                    nominal_scores = nominal_test_scores[rep]
                    np.testing.assert_allclose(
                        shifted_scores[:onset], nominal_scores[:onset],
                        rtol=0, atol=1e-10,
                        err_msg="Detector score changed before event onset",
                    )

                    for window in WINDOWS:
                        base_roll = causal_rolling_mean(nominal_scores, window)
                        shift_roll = causal_rolling_mean(shifted_scores, window)
                        threshold = thresholds[window]
                        base_alert = base_roll > threshold
                        shift_alert = shift_roll > threshold
                        np.testing.assert_array_equal(
                            base_alert[:onset], shift_alert[:onset],
                            err_msg="Non-causal pre-onset alerts",
                        )

                        post = slice(onset, horizon_end)
                        pre = slice(onset - EVALUATION_HORIZON, onset)
                        changed_alerts = (
                            shift_alert[post] & ~base_alert[post]
                        )
                        latency = first_true_offset(shift_alert[post])
                        excess_latency = first_true_offset(changed_alerts)
                        events.append({
                            "noise_profile": profile_name,
                            "solar_bias": bias,
                            "onset_step": onset,
                            "noise_replicate": rep,
                            "window_steps": window,
                            "p99_threshold": threshold,
                            "nominal_prealert_fraction": float(np.mean(base_alert[pre])),
                            "nominal_postalert_fraction": float(np.mean(base_alert[post])),
                            "shift_postalert_fraction": float(np.mean(shift_alert[post])),
                            "net_extra_alert_fraction": float(np.mean(
                                shift_alert[post].astype(float) - base_alert[post].astype(float)
                            )),
                            "new_alert_fraction": float(np.mean(changed_alerts)),
                            "first_shift_alert_latency": latency,
                            "first_new_alert_latency": excess_latency,
                            "new_alert_within_24": int(np.isfinite(excess_latency) and excess_latency < 24),
                            "new_alert_within_48": int(np.isfinite(excess_latency) and excess_latency < 48),
                            "new_alert_within_96": int(np.isfinite(excess_latency) and excess_latency < 96),
                        })
            print(f"  {bias:+.0%} shifts evaluated", flush=True)

    runs = pd.DataFrame(events)
    summary = runs.groupby(
        ["noise_profile", "solar_bias", "window_steps"], as_index=False,
    ).agg(
        n_events=("noise_replicate", "size"),
        nominal_prealert_fraction=("nominal_prealert_fraction", "mean"),
        nominal_postalert_fraction=("nominal_postalert_fraction", "mean"),
        shift_postalert_fraction=("shift_postalert_fraction", "mean"),
        net_extra_alert_fraction=("net_extra_alert_fraction", "mean"),
        mean_new_alert_fraction=("new_alert_fraction", "mean"),
        median_first_new_alert_latency=("first_new_alert_latency", "median"),
        new_alert_within_24=("new_alert_within_24", "mean"),
        new_alert_within_48=("new_alert_within_48", "mean"),
        new_alert_within_96=("new_alert_within_96", "mean"),
    )

    for path in (args.events_out, args.summary_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.events_out, index=False)
    summary.to_csv(args.summary_out, index=False)

    print("\n" + "=" * 98)
    print("TEMPORAL OOD ONSET DETECTION SUMMARY")
    print("=" * 98)
    columns = [
        "noise_profile", "solar_bias", "window_steps", "n_events",
        "nominal_prealert_fraction", "shift_postalert_fraction",
        "net_extra_alert_fraction", "median_first_new_alert_latency",
        "new_alert_within_24", "new_alert_within_48", "new_alert_within_96",
    ]
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved event records: {args.events_out}")
    print(f"Saved aggregate: {args.summary_out}")
    print("A 'new alert' crosses P99 in the biased trajectory but not its paired nominal trajectory.")
    print("This uses shared original weather/trajectory and independent synthetic noise; it is not a control outcome.")


if __name__ == "__main__":
    main()
