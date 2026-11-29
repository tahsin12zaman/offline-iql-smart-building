"""Shared noisy observations for policy and OOD scoring in CityLearn.

Five-seed paired comparison of Guarded IQL, instantaneous noise-aware trust,
and 24-step temporal trust. At each timestep the SAME synthetic noisy 52-D
observation is sent to both the IQL model and the trust detector.

The BasicRBC input and actual building comfort state are not sensor-corrupted:
this remains a partial-noise simulation with an ORACLE comfort guardrail.
The calibrated reference is the one from the prior detector-only noise study.
This script does not overwrite any existing experimental result files.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import evaluate_citylearn_trust_solar_forecast as solar
from evaluate_citylearn_guarded_v2 import load_iql_model
from evaluate_citylearn_trust_aware import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_REFERENCE
from evaluate_citylearn_noise_aware_ood import add_detector_noise
from evaluate_citylearn_temporal_trust_closedloop import (
    ENSEMBLE_DIR,
    RESULTS_DIR,
    WINDOWS,
    calibrate_noise_aware_thresholds,
    get_scenarios,
    paired_deltas,
    summarise_deltas,
    temporal_vs_instant,
    summarise_direct,
)

CONTROLLERS = ("guarded", "instant_p99", "temporal_p99_24")


class NoisyObservationPair:
    """Deterministic per-timestep shared noise with strict observation audit."""

    def __init__(self, model, original_score, groups, profile, *, noise_seed, window):
        self.model = model
        self.original_score = original_score
        self.groups = groups
        self.profile = profile
        self.noise_seed = noise_seed
        self.window = window
        self.predictions = 0
        self.score_calls = 0
        self.history = deque(maxlen=window)
        self.last_score_step = None
        self.last_score_value = None
        self._cache = {}

    def noisy_at(self, step, observation):
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if obs.shape != (52,):
            raise RuntimeError(f"Expected 52 observation elements, got {obs.shape}")
        if not np.all(np.isfinite(obs)):
            raise RuntimeError(f"Nonfinite observation at step {step}")

        if step not in self._cache:
            # One random stream for one physical timestep, independent of call order.
            # The same seed is used for all controller variants in a scenario.
            rng = np.random.default_rng(
                np.random.SeedSequence([self.noise_seed, int(step)])
            )
            altered = add_detector_noise(
                obs.reshape(1, -1).copy(), self.groups, self.profile, rng
            ).astype(np.float32)[0]
            self._cache[step] = (obs.copy(), altered.copy())
        else:
            previously_clean, altered = self._cache[step]
            np.testing.assert_allclose(
                obs, previously_clean, atol=1e-6, rtol=1e-6,
                err_msg=(
                    f"Policy and OOD detector received different source observations "
                    f"at timestep {step}; shared-noise comparison invalid."
                ),
            )
        return self._cache[step][1].copy()

    def predict(self, observations):
        raw = np.asarray(observations, dtype=np.float32)
        if raw.shape != (1, 52):
            raise RuntimeError(f"Expected single batched 52-D policy observation, got {raw.shape}")
        step = self.predictions
        noisy = self.noisy_at(step, raw[0])
        self.predictions += 1
        return self.model.predict(noisy.reshape(1, -1))

    def score(self, observation, step, time_mean, safe_std, mask):
        step = int(step)
        if self.last_score_step == step:
            return self.last_score_value
        if self.last_score_step is not None and step != self.last_score_step + 1:
            raise RuntimeError(
                f"Nonconsecutive detector score steps: {self.last_score_step}, {step}"
            )
        noisy = self.noisy_at(step, observation)
        raw = float(self.original_score(noisy, step, time_mean, safe_std, mask))
        if not np.isfinite(raw):
            raise RuntimeError(f"Nonfinite detector score at timestep {step}")
        self.history.append(raw)
        value = float(np.mean(self.history))
        self.score_calls += 1
        self.last_score_step = step
        self.last_score_value = value
        return value


def run_shared_noise(
    model, schema, bias, controller, reference_parts, groups, profile,
    thresholds, steps, noise_seed,
):
    if controller == "guarded":
        effective = "guarded"
        window = 1
    elif controller in WINDOWS:
        effective = "trust_aware_guarded"
        window = WINDOWS[controller]
    else:
        raise ValueError(f"Unknown controller {controller}")

    original_score = getattr(solar, "calculate_ood_score", None)
    if not callable(original_score):
        raise RuntimeError("Solar evaluator does not expose calculate_ood_score")
    pair = NoisyObservationPair(
        model, original_score, groups, profile, noise_seed=noise_seed,
        window=window,
    )
    time_mean, safe_std, mask = reference_parts
    with patch.object(solar, "calculate_ood_score", pair.score):
        metrics, _, _ = solar.evaluate_controller(
            algo=pair,
            schema=schema,
            controller=effective,
            forecast_bias=bias,
            max_steps=steps,
            time_mean=time_mean,
            safe_time_std=safe_std,
            active_mask=mask,
            ood_threshold=thresholds[window],
            risk_margin=0.50,
        )

    if pair.predictions != steps:
        raise RuntimeError(
            f"Only {pair.predictions} policy predictions for {steps} expected steps"
        )
    if effective == "trust_aware_guarded" and pair.score_calls != steps:
        raise RuntimeError(
            f"Only {pair.score_calls} detector calls for {steps} expected steps"
        )
    if effective == "trust_aware_guarded":
        # For each timestep, the observation passed to the policy was verified
        # identical (before augmentation) to that passed to the OOD scorer.
        if any(t not in pair._cache for t in range(steps)):
            raise RuntimeError("Missing cached noisy observation for some timestep")
    return dict(metrics), pair.predictions, pair.score_calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=719)
    parser.add_argument("--policy-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--calibration-replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()

    if not 1 <= args.steps <= 719:
        parser.error("--steps must be in [1, 719]")
    if args.calibration_replicates < 2:
        parser.error("At least two calibration replicates required")
    if not args.policy_seeds or len(set(args.policy_seeds)) != len(args.policy_seeds):
        parser.error("Provide unique policy seed identifiers")

    print("SHARED POLICY + DETECTOR NOISE: CLOSED-LOOP EVALUATION", flush=True)
    print("Synthetic noise affects both IQL and OOD inputs; simulator-state guardrail remains oracle.")

    reference_parts, groups, profile, thresholds, _ = calibrate_noise_aware_thresholds(
        DEFAULT_REFERENCE, DEFAULT_DATA, DEFAULT_MODEL,
        args.steps, args.calibration_replicates, args.seed,
    )
    print(f"Moderate noise profile: {profile}")
    print(f"Instantaneous P99: {thresholds[1]:.6f}")
    print(f"24-step P99: {thresholds[24]:.6f}", flush=True)

    records = []
    scenarios = get_scenarios()
    for seed in args.policy_seeds:
        model_path = ENSEMBLE_DIR / f"citylearn_iql_seed_{seed}.d3"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = load_iql_model(DEFAULT_DATA, model_path)
        for scenario_number, (family, condition, schema, bias) in enumerate(scenarios):
            for controller in CONTROLLERS:
                print(f"seed={seed} {family}/{condition} {controller}", flush=True)
                # Pair noise across controllers within the same seed and scenario.
                noise_seed = args.seed + (100000 * seed) + (1000 * scenario_number)
                metrics, policy_calls, detector_calls = run_shared_noise(
                    model, schema, bias, controller, reference_parts,
                    groups, profile, thresholds, args.steps, noise_seed,
                )
                records.append({
                    **metrics,
                    "seed": seed, "shift_family": family, "condition": condition,
                    "forecast_bias": bias, "controller": controller,
                    "detector_window": WINDOWS.get(controller, 1),
                    "detector_p99": thresholds[WINDOWS.get(controller, 1)],
                    "policy_calls": policy_calls, "detector_calls": detector_calls,
                    "noise_profile": "moderate_shared_policy_detector",
                    "comfort_guardrail_source": "oracle_environment_state",
                })

    runs = pd.DataFrame(records)
    expected = len(args.policy_seeds) * len(scenarios) * len(CONTROLLERS)
    if len(runs) != expected:
        raise RuntimeError(f"Expected {expected} run rows, got {len(runs)}")
    deltas = paired_deltas(runs)
    aggregate = summarise_deltas(deltas)
    direct = temporal_vs_instant(runs)
    direct_summary = summarise_direct(direct)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "runs": RESULTS_DIR / "citylearn_shared_noisy_observations_runs.csv",
        "deltas": RESULTS_DIR / "citylearn_shared_noisy_observations_deltas.csv",
        "aggregate": RESULTS_DIR / "citylearn_shared_noisy_observations_aggregate.csv",
        "direct_runs": RESULTS_DIR / "citylearn_shared_noisy_temporal_vs_instant_runs.csv",
        "direct_aggregate": RESULTS_DIR / "citylearn_shared_noisy_temporal_vs_instant_aggregate.csv",
    }
    runs.to_csv(outputs["runs"], index=False)
    deltas.to_csv(outputs["deltas"], index=False)
    aggregate.to_csv(outputs["aggregate"], index=False)
    direct.to_csv(outputs["direct_runs"], index=False)
    direct_summary.to_csv(outputs["direct_aggregate"], index=False)

    print("\n" + "=" * 100)
    print("SHARED-NOISE TRUST VS GUARDED")
    print("=" * 100)
    columns = [
        "shift_family", "condition", "controller", "n_seeds",
        "mean_low_trust_fraction", "comfort_reduction_vs_guarded_pct_mean",
        "comfort_reduction_vs_guarded_pct_ci95_halfwidth",
        "energy_change_vs_guarded_pct_mean", "reward_change_vs_guarded_mean",
    ]
    print(aggregate[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 100)
    print("SHARED-NOISE TEMPORAL VS INSTANT (PAIRED SEEDS)")
    print("=" * 100)
    direct_columns = [
        "shift_family", "condition", "n_seeds",
        "temporal_vs_instant_comfort_reduction_pct_mean",
        "temporal_vs_instant_comfort_reduction_pct_ci95_halfwidth",
        "temporal_vs_instant_energy_change_pct_mean",
        "temporal_vs_instant_energy_change_pct_ci95_halfwidth",
        "temporal_vs_instant_reward_change_mean",
        "temporal_vs_instant_reward_change_ci95_halfwidth",
    ]
    print(direct_summary[direct_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")
    print("LIMITATION: BasicRBC input and comfort guardrail use clean simulator state (oracle).")
    print("LIMITATION: Same building/weather trajectories and synthetic independent noise across policy seeds.")


if __name__ == "__main__":
    main()
