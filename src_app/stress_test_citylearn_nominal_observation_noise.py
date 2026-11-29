"""Measure P99 detector sensitivity to small observation noise.

CityLearn and IQL receive clean observations.
Only copies sent to OOD scoring are perturbed.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

for directory in (
    ROOT / "src_app",
    ROOT / "external" / "CityLearn",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


from citylearn.citylearn import CityLearnEnv

from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
    obs_to_array,
    take_step,
)

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    ORIGINAL_SCHEMA,
    calculate_ood_score,
    load_trust_reference,
)

from evaluate_citylearn_graded_trust import (
    calculate_global_severity,
)

from evaluate_citylearn_solar_forecast_shift import (
    get_observation_names,
    find_forecast_indices,
)


# Noise values represent standard deviations.
# Solar noise is relative to forecast magnitude.
NOISE_SETTINGS = {
    "indoor_temperature": (
        "degC",
        [0.001, 0.005, 0.01, 0.05, 0.1],
    ),
    "outdoor_temperature": (
        "degC",
        [0.005, 0.01, 0.05, 0.1],
    ),
    "solar_forecast": (
        "fraction",
        [0.001, 0.005, 0.01, 0.02],
    ),
}


def collect_clean_rollout(
    algo,
    max_steps,
):
    env = CityLearnEnv(
        str(ORIGINAL_SCHEMA),
        central_agent=True,
    )

    try:
        obs = obs_to_array(
            env.reset()
        )

        names = get_observation_names(
            env,
            len(obs),
        )

        low = np.asarray(
            env.action_space[0].low,
            dtype=np.float32,
        )

        high = np.asarray(
            env.action_space[0].high,
            dtype=np.float32,
        )

        observations = []

        for _ in range(max_steps):
            observations.append(
                obs.copy()
            )

            action = algo.predict(
                obs.reshape(1, -1)
            )[0].astype(np.float32)

            action = np.clip(
                action,
                low,
                high,
            )

            (
                next_obs,
                _,
                done,
                _,
            ) = take_step(
                env,
                action,
            )

            obs = obs_to_array(
                next_obs
            )

            if done:
                break

        return (
            np.asarray(
                observations,
                dtype=np.float32,
            ),
            names,
        )

    finally:
        env.close()


def score_trajectory(
    observations,
    time_mean,
    safe_time_std,
    global_std,
    mask,
):
    ood_scores = np.array(
        [
            calculate_ood_score(
                obs,
                timestep,
                time_mean,
                safe_time_std,
                mask,
            )
            for timestep, obs
            in enumerate(observations)
        ],
        dtype=np.float64,
    )

    global_scores = np.array(
        [
            calculate_global_severity(
                obs,
                timestep,
                time_mean,
                global_std,
                mask,
            )
            for timestep, obs
            in enumerate(observations)
        ],
        dtype=np.float64,
    )

    return (
        ood_scores,
        global_scores,
    )


def create_noisy_observations(
    clean,
    indices,
    family,
    sigma,
    rng,
):
    noisy = clean.copy()

    shape = (
        len(clean),
        len(indices),
    )

    if family == "solar_forecast":
        multipliers = (
            1.0
            + rng.normal(
                0.0,
                sigma,
                size=shape,
            )
        )

        noisy[:, indices] = np.maximum(
            clean[:, indices] * multipliers,
            0.0,
        )

    else:
        noise = rng.normal(
            0.0,
            sigma,
            size=shape,
        )

        noisy[:, indices] += (
            noise.astype(np.float32)
        )

    return noisy


def describe_scores(
    scores,
    severity,
    baseline_alerts,
    threshold,
    *,
    family,
    sigma,
    unit,
    noise_seed,
):
    alerts = scores > threshold

    return {
        "family": family,
        "noise_std": sigma,
        "unit": unit,
        "noise_seed": noise_seed,
        "n_steps": len(scores),

        "mean_ood_score":
            float(scores.mean()),

        "mean_global_severity":
            float(severity.mean()),

        "alert_fraction":
            float(alerts.mean()),

        "new_alert_fraction":
            float(
                np.mean(
                    alerts & ~baseline_alerts
                )
            ),

        "lost_baseline_alert_fraction":
            float(
                np.mean(
                    ~alerts & baseline_alerts
                )
            ),

        "alert_count":
            int(alerts.sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--noise-seeds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=20261105,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
    )

    parser.add_argument(
        "--runs-out",
        type=Path,
        default=(
            ROOT
            / "results"
            / "citylearn_nominal_noise_stress_runs.csv"
        ),
    )

    parser.add_argument(
        "--aggregate-out",
        type=Path,
        default=(
            ROOT
            / "results"
            / "citylearn_nominal_noise_stress_aggregate.csv"
        ),
    )

    args = parser.parse_args()

    if not 1 <= args.max_steps <= 719:
        parser.error(
            "--max-steps must be in [1, 719]"
        )

    if args.noise_seeds < 1:
        parser.error(
            "--noise-seeds must be >= 1"
        )

    (
        time_mean,
        safe_time_std,
        mask,
        threshold,
    ) = load_trust_reference(
        args.reference,
        "p99",
    )

    with np.load(
        args.reference
    ) as reference:
        global_std = reference[
            "global_std"
        ].astype(np.float32)

    print(
        "Loading anchor IQL and collecting "
        "one clean original-scenario trajectory..."
    )

    algo = load_iql_model(
        DEFAULT_DATA,
        DEFAULT_MODEL,
    )

    clean, names = collect_clean_rollout(
        algo,
        args.max_steps,
    )

    indoor = [
        i
        for i, name in enumerate(names)
        if name
        == "indoor_dry_bulb_temperature"
    ]

    outdoor_names = {
        "outdoor_dry_bulb_temperature",
    } | {
        f"outdoor_dry_bulb_temperature_predicted_{h}"
        for h in (1, 2, 3)
    }

    outdoor = [
        i
        for i, name in enumerate(names)
        if name in outdoor_names
    ]

    solar = find_forecast_indices(
        names
    )

    indices_by_family = {
        "indoor_temperature": indoor,
        "outdoor_temperature": outdoor,
        "solar_forecast": solar,
    }

    if (
        len(indoor) != 3
        or len(outdoor) != 4
        or len(solar) != 6
    ):
        raise RuntimeError(
            "Unexpected observation layout: "
            f"{indices_by_family}"
        )

    clean_ood, clean_severity = (
        score_trajectory(
            clean,
            time_mean,
            safe_time_std,
            global_std,
            mask,
        )
    )

    baseline_alerts = (
        clean_ood > threshold
    )

    print(
        f"P99 threshold: {threshold:.9f}"
    )

    print(
        "Clean nominal alerts: "
        f"{baseline_alerts.sum()}/{len(clean)} "
        f"= {baseline_alerts.mean():.2%}"
    )

    print(
        "Affected indices:",
        indices_by_family,
    )

    rows = [
        describe_scores(
            clean_ood,
            clean_severity,
            baseline_alerts,
            threshold,
            family="clean_nominal",
            sigma=0.0,
            unit="none",
            noise_seed=-1,
        )
    ]

    for family_id, (
        family,
        (unit, sigmas),
    ) in enumerate(
        NOISE_SETTINGS.items()
    ):
        indices = indices_by_family[
            family
        ]

        for sigma_id, sigma in enumerate(
            sigmas
        ):
            alert_rates = []

            for noise_seed in range(
                args.noise_seeds
            ):
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [
                            args.random_seed,
                            family_id,
                            sigma_id,
                            noise_seed,
                        ]
                    )
                )

                noisy = (
                    create_noisy_observations(
                        clean,
                        indices,
                        family,
                        sigma,
                        rng,
                    )
                )

                scores, severity = (
                    score_trajectory(
                        noisy,
                        time_mean,
                        safe_time_std,
                        global_std,
                        mask,
                    )
                )

                row = describe_scores(
                    scores,
                    severity,
                    baseline_alerts,
                    threshold,
                    family=family,
                    sigma=sigma,
                    unit=unit,
                    noise_seed=noise_seed,
                )

                rows.append(
                    row
                )

                alert_rates.append(
                    row["alert_fraction"]
                )

            print(
                f"{family:20s} "
                f"std={sigma:g} "
                f"{unit:8s}: "
                f"alert={np.mean(alert_rates):.2%} "
                f"(range "
                f"{min(alert_rates):.2%}-"
                f"{max(alert_rates):.2%})"
            )

    runs = pd.DataFrame(
        rows
    )

    aggregate = runs.groupby(
        [
            "family",
            "noise_std",
            "unit",
        ],
        as_index=False,
    ).agg(
        n_noise_seeds=(
            "noise_seed",
            "size",
        ),

        mean_alert_fraction=(
            "alert_fraction",
            "mean",
        ),

        min_alert_fraction=(
            "alert_fraction",
            "min",
        ),

        max_alert_fraction=(
            "alert_fraction",
            "max",
        ),

        mean_new_alert_fraction=(
            "new_alert_fraction",
            "mean",
        ),

        mean_ood_score=(
            "mean_ood_score",
            "mean",
        ),

        mean_global_severity=(
            "mean_global_severity",
            "mean",
        ),
    )

    for path in (
        args.runs_out,
        args.aggregate_out,
    ):
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    runs.to_csv(
        args.runs_out,
        index=False,
    )

    aggregate.to_csv(
        args.aggregate_out,
        index=False,
    )

    print()
    print("=" * 78)
    print(
        "NOMINAL OBSERVATION-NOISE STRESS TEST"
    )
    print("=" * 78)

    print(
        aggregate.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print("Saved:")
    print(args.runs_out)
    print(args.aggregate_out)

    print()
    print(
        "Note: These are detector alerts under "
        "synthetic measurement uncertainty, "
        "not measured field false-positive rates."
    )


if __name__ == "__main__":
    main()