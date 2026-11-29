"""Stress-test noise-aware OOD calibration against genuine CityLearn shifts.

Noise is applied only to the detector; the policy sees the normal scenario
observation (including any deliberately shifted solar forecast).
This is a synthetic calibration study, not field sensor validation.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src_app", ROOT / "external" / "CityLearn"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from citylearn.citylearn import CityLearnEnv
from evaluate_citylearn_guarded_v2 import load_iql_model, obs_to_array, take_step
from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_REFERENCE, SCENARIOS,
    load_trust_reference,
)
from evaluate_citylearn_solar_forecast_shift import (
    apply_forecast_bias, find_forecast_indices, get_observation_names,
)

# These are illustrative observation-noise assumptions, not measured budgets.
# Tuple: indoor temperature (degC), outdoor temperature (degC),
# relative solar-forecast error (fraction).
NOISE_PROFILES = {
    "low": (0.01, 0.01, 0.001),
    "moderate": (0.10, 0.10, 0.01),
}
SOLAR_BIASES = [-0.50, -0.25, -0.10, -0.05, 0.05, 0.10, 0.25, 0.50]


def score_trajectory(observations, time_mean, safe_std, mask):
    length = len(observations)
    if length > len(time_mean):
        raise ValueError("Rollout exceeds time-conditioned reference length.")
    standardized = (observations - time_mean[:length]) / safe_std[:length]
    return np.sqrt(np.mean(standardized[:, mask] ** 2, axis=1))


def feature_groups(names):
    indoor = [i for i, name in enumerate(names)
              if name == "indoor_dry_bulb_temperature"]
    outdoor_names = {"outdoor_dry_bulb_temperature"} | {
        f"outdoor_dry_bulb_temperature_predicted_{k}" for k in (1, 2, 3)
    }
    outdoor = [i for i, name in enumerate(names) if name in outdoor_names]
    solar = find_forecast_indices(names)
    if (len(indoor), len(outdoor), len(solar)) != (3, 4, 6):
        raise RuntimeError(f"Unexpected observation layout: {indoor, outdoor, solar}")
    return indoor, outdoor, solar


def add_detector_noise(clean, groups, profile, rng):
    indoor, outdoor, solar = groups
    indoor_sigma, outdoor_sigma, solar_sigma = profile
    noisy = clean.copy()
    noisy[:, indoor] += rng.normal(0, indoor_sigma, (len(clean), len(indoor)))
    noisy[:, outdoor] += rng.normal(0, outdoor_sigma, (len(clean), len(outdoor)))
    factors = 1 + rng.normal(0, solar_sigma, (len(clean), len(solar)))
    noisy[:, solar] = np.maximum(clean[:, solar] * factors, 0.0)
    return noisy


def collect_policy_observations(algo, schema, solar_bias, max_steps):
    env = CityLearnEnv(str(schema), central_agent=True)
    try:
        obs = obs_to_array(env.reset())
        names = get_observation_names(env, len(obs))
        forecast_indices = find_forecast_indices(names)
        low = np.asarray(env.action_space[0].low, dtype=np.float32)
        high = np.asarray(env.action_space[0].high, dtype=np.float32)
        observations = []
        for _ in range(max_steps):
            policy_obs = obs.copy() if solar_bias is None else apply_forecast_bias(
                obs, forecast_indices, solar_bias
            )
            observations.append(policy_obs.copy())
            action = np.asarray(algo.predict(policy_obs.reshape(1, -1))[0], dtype=np.float32)
            action = np.clip(action, low, high)
            next_obs, _, done, _ = take_step(env, action)
            obs = obs_to_array(next_obs)
            if done:
                break
        return np.asarray(observations, dtype=np.float32), names
    finally:
        env.close()


def seeded_noise(observations, groups, profile, *, seed, profile_id, partition_id, replicate):
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, profile_id, partition_id, replicate]
    ))
    return add_detector_noise(observations, groups, profile, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--calibration-replicates", type=int, default=20)
    parser.add_argument("--test-replicates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "citylearn_noise_aware_ood_validation.csv")
    args = parser.parse_args()
    if args.max_steps < 1 or args.max_steps > 719:
        parser.error("--max-steps must be 1..719")
    if args.calibration_replicates < 2 or args.test_replicates < 1:
        parser.error("Need at least two calibration replicates and one test replicate")

    time_mean, safe_std, mask, original_threshold = load_trust_reference(
        args.reference, "p99"
    )
    algo = load_iql_model(args.data, args.model)

    scenarios = [("nominal", "Original", SCENARIOS[0][2], None)]
    scenarios += [("thermal", name, schema, None) for name, _, schema in SCENARIOS[1:]]
    scenarios += [("solar_forecast", f"{bias:+.0%}", SCENARIOS[0][2], bias)
                  for bias in SOLAR_BIASES]

    # Collect once. Every detector condition uses the corresponding *actual*
    # shifted-policy trajectory; injected measurement noise never affects policy.
    trajectories = {}
    names = None
    for family, condition, schema, bias in scenarios:
        print(f"Collecting {family}: {condition}", flush=True)
        trajectory, current_names = collect_policy_observations(
            algo, schema, bias, args.max_steps
        )
        if names is None:
            names = current_names
        elif current_names != names:
            raise RuntimeError(f"Observation layout mismatch: {family} {condition}")
        if len(trajectory) != args.max_steps:
            raise RuntimeError(f"Unexpected rollout length: {family} {condition}")
        trajectories[(family, condition)] = trajectory

    groups = feature_groups(names)
    nominal = trajectories[("nominal", "Original")]
    rows = []

    for profile_id, (profile_name, profile) in enumerate(NOISE_PROFILES.items()):
        calibration_scores = []
        for rep in range(args.calibration_replicates):
            noisy = seeded_noise(
                nominal, groups, profile, seed=args.seed,
                profile_id=profile_id, partition_id=0, replicate=rep,
            )
            calibration_scores.append(score_trajectory(noisy, time_mean, safe_std, mask))
        threshold = float(np.quantile(np.concatenate(calibration_scores), 0.99))
        print(f"\nProfile {profile_name}: clean P99={original_threshold:.6f}, "
              f"noise-aware P99={threshold:.6f}", flush=True)

        nominal_test_scores = []
        for rep in range(args.test_replicates):
            noisy = seeded_noise(
                nominal, groups, profile, seed=args.seed,
                profile_id=profile_id, partition_id=1, replicate=rep,
            )
            nominal_test_scores.append(score_trajectory(noisy, time_mean, safe_std, mask))
        nominal_flat = np.concatenate(nominal_test_scores)

        for family, condition, _, _ in scenarios:
            trajectory = trajectories[(family, condition)]
            shifted_test_scores = []
            for rep in range(args.test_replicates):
                noisy = seeded_noise(
                    trajectory, groups, profile, seed=args.seed,
                    profile_id=profile_id, partition_id=1, replicate=rep,
                )
                shifted_test_scores.append(score_trajectory(noisy, time_mean, safe_std, mask))
            scored = np.concatenate(shifted_test_scores)
            if family == "nominal":
                auroc = float("nan")
            else:
                labels = np.concatenate([
                    np.zeros(len(nominal_flat), dtype=np.int8),
                    np.ones(len(scored), dtype=np.int8),
                ])
                auroc = float(roc_auc_score(labels, np.concatenate([nominal_flat, scored])))
            rows.append({
                "noise_profile": profile_name,
                "indoor_std_c": profile[0],
                "outdoor_std_c": profile[1],
                "solar_relative_std": profile[2],
                "shift_family": family,
                "condition": condition,
                "old_p99": original_threshold,
                "noise_aware_p99": threshold,
                "old_p99_alert_fraction": float(np.mean(scored > original_threshold)),
                "noise_aware_alert_fraction": float(np.mean(scored > threshold)),
                "mean_ood_score": float(np.mean(scored)),
                "auroc_vs_noisy_nominal": auroc,
                "test_replicates": args.test_replicates,
            })

    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print("\n" + "=" * 80)
    print("NOISE-AWARE OOD CALIBRATION AND SHIFT DETECTION")
    print("=" * 80)
    columns = ["noise_profile", "shift_family", "condition",
               "noise_aware_p99", "old_p99_alert_fraction",
               "noise_aware_alert_fraction", "auroc_vs_noisy_nominal"]
    print(result[columns].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nSaved: {args.out}")
    print("Note: Calibrated and evaluated on independent noise realizations, "
          "but the same nominal weather/building trajectory.")


if __name__ == "__main__":
    main()
