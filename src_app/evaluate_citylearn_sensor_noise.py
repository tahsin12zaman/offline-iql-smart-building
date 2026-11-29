from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITYLEARN_ROOT = PROJECT_ROOT / "external" / "CityLearn"

if str(CITYLEARN_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(CITYLEARN_ROOT),
    )


from citylearn.citylearn import CityLearnEnv

from evaluate_citylearn_guarded_v2 import (
    collect_metrics,
    load_iql_model,
    obs_to_array,
    reward_to_float,
    take_step,
)

from evaluate_citylearn_trust_aware import (
    calculate_ood_score,
    load_trust_reference,
)


DEFAULT_SCHEMA = (
    PROJECT_ROOT
    / "external"
    / "CityLearn"
    / "data"
    / "datasets"
    / "citylearn_challenge_2023_phase_2_local_evaluation"
    / "schema.json"
)

DEFAULT_DATA = (
    PROJECT_ROOT
    / "data"
    / "citylearn_logged_multi.npz"
)

DEFAULT_MODEL = (
    PROJECT_ROOT
    / "results"
    / "citylearn_iql_seed_1.d3"
)

DEFAULT_REFERENCE = (
    PROJECT_ROOT
    / "results"
    / "citylearn_time_conditioned_reference.npz"
)

DEFAULT_SCORES_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_sensor_noise_scores.csv"
)

DEFAULT_SUMMARY_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_sensor_noise_summary.csv"
)

DEFAULT_AUROC_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_sensor_noise_auroc.csv"
)


DEFAULT_NOISE_LEVELS = [
    0.0,
    0.10,
    0.25,
    0.50,
    1.00,
]


def get_observation_names(
    env,
    observation_dim,
):
    names = list(
        env.observation_names[0]
    )

    if len(names) != observation_dim:
        raise RuntimeError(
            "Observation-name count does not match "
            "flattened observation dimension: "
            f"names={len(names)}, "
            f"observation_dim={observation_dim}"
        )

    return names


def find_sensor_indices(
    observation_names,
    sensor_name,
):
    # First try exact CityLearn names.
    indices = [
        i
        for i, name
        in enumerate(observation_names)
        if name == sensor_name
    ]

    # Some CityLearn configurations may prefix
    # centralized names with building identifiers.
    if not indices:
        indices = [
            i
            for i, name
            in enumerate(observation_names)
            if str(name).endswith(
                sensor_name
            )
        ]

    if not indices:
        raise RuntimeError(
            f"Could not find sensor '{sensor_name}'.\n"
            f"Available observation names:\n"
            + "\n".join(
                f"  {i:02d}: {name}"
                for i, name
                in enumerate(
                    observation_names
                )
            )
        )

    return indices


def apply_sensor_noise(
    observation,
    sensor_indices,
    sigma,
    rng,
):
    noisy = observation.copy()

    if sigma <= 0.0:
        return noisy

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=len(sensor_indices),
    ).astype(np.float32)

    noisy[
        sensor_indices
    ] += noise

    return noisy


def evaluate_noise_level(
    algo,
    schema,
    sigma,
    random_seed,
    max_steps,
    time_mean,
    safe_time_std,
    active_mask,
    threshold95,
    threshold99,
    sensor_name,
):
    env = CityLearnEnv(
        str(schema),
        central_agent=True,
    )

    try:
        action_space = env.action_space[0]

        low = np.asarray(
            action_space.low,
            dtype=np.float32,
        )

        high = np.asarray(
            action_space.high,
            dtype=np.float32,
        )

        true_obs = obs_to_array(
            env.reset()
        )

        observation_names = (
            get_observation_names(
                env,
                len(true_obs),
            )
        )

        sensor_indices = (
            find_sensor_indices(
                observation_names,
                sensor_name,
            )
        )

        rng = np.random.default_rng(
            random_seed
        )

        total_reward = 0.0
        steps = 0
        rows = []

        for step in range(max_steps):

            noisy_obs = apply_sensor_noise(
                observation=true_obs,
                sensor_indices=sensor_indices,
                sigma=sigma,
                rng=rng,
            )

            ood_score = calculate_ood_score(
                noisy_obs,
                step,
                time_mean,
                safe_time_std,
                active_mask,
            )

            action = algo.predict(
                noisy_obs.reshape(
                    1,
                    -1,
                )
            )[0].astype(
                np.float32
            )

            action = np.clip(
                action,
                low,
                high,
            )

            row = {
                "noise_sigma_c":
                    sigma,
                "step":
                    step,
                "ood_score":
                    ood_score,
                "above_p95":
                    bool(
                        ood_score
                        > threshold95
                    ),
                "above_p99":
                    bool(
                        ood_score
                        > threshold99
                    ),
            }

            for j, index in enumerate(
                sensor_indices
            ):
                row[
                    f"sensor_{j}_index"
                ] = index

                row[
                    f"sensor_{j}_true"
                ] = float(
                    true_obs[index]
                )

                row[
                    f"sensor_{j}_noisy"
                ] = float(
                    noisy_obs[index]
                )

                row[
                    f"sensor_{j}_error"
                ] = float(
                    noisy_obs[index]
                    - true_obs[index]
                )

            rows.append(row)

            (
                next_obs,
                reward,
                done,
                _,
            ) = take_step(
                env,
                action,
            )

            total_reward += (
                reward_to_float(
                    reward
                )
            )

            steps += 1

            true_obs = obs_to_array(
                next_obs
            )

            if done:
                break

        metrics = collect_metrics(
            env,
            total_reward,
            steps,
        )

        scores = np.asarray(
            [
                row["ood_score"]
                for row in rows
            ],
            dtype=float,
        )

        summary = {
            "noise_sigma_c":
                sigma,

            "sensor_name":
                sensor_name,

            "sensor_dimension_count":
                len(sensor_indices),

            "steps":
                steps,

            "mean_ood_score":
                float(
                    np.mean(scores)
                ),

            "std_ood_score":
                float(
                    np.std(scores)
                ),

            "median_ood_score":
                float(
                    np.median(scores)
                ),

            "p90_ood_score":
                float(
                    np.quantile(
                        scores,
                        0.90,
                    )
                ),

            "p95_ood_score":
                float(
                    np.quantile(
                        scores,
                        0.95,
                    )
                ),

            "p99_ood_score":
                float(
                    np.quantile(
                        scores,
                        0.99,
                    )
                ),

            "p95_exceedance":
                float(
                    np.mean(
                        scores
                        > threshold95
                    )
                ),

            "p99_exceedance":
                float(
                    np.mean(
                        scores
                        > threshold99
                    )
                ),

            "reward":
                metrics["reward"],

            "net_electricity_consumption":
                metrics[
                    "net_electricity_consumption"
                ],

            "electricity_cost":
                metrics[
                    "electricity_cost"
                ],

            "carbon_emission":
                metrics[
                    "carbon_emission"
                ],

            "peak_net_electricity":
                metrics[
                    "peak_net_electricity"
                ],

            "worst_overheating":
                metrics[
                    "worst_building_overheating_discomfort"
                ],

            "worst_overcooling":
                metrics[
                    "worst_building_overcooling_discomfort"
                ],

            "worst_combined":
                metrics[
                    "worst_building_combined_discomfort"
                ],
        }

        return (
            pd.DataFrame(rows),
            summary,
            observation_names,
            sensor_indices,
        )

    finally:
        env.close()


def calculate_auroc(
    nominal_scores,
    shifted_scores,
):
    labels = np.concatenate(
        [
            np.zeros(
                len(nominal_scores),
                dtype=np.int32,
            ),
            np.ones(
                len(shifted_scores),
                dtype=np.int32,
            ),
        ]
    )

    scores = np.concatenate(
        [
            nominal_scores,
            shifted_scores,
        ]
    )

    return float(
        roc_auc_score(
            labels,
            scores,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CityLearn IQL and "
            "time-conditioned OOD detection "
            "under online sensor noise."
        )
    )

    parser.add_argument(
        "--schema",
        default=str(
            DEFAULT_SCHEMA
        ),
    )

    parser.add_argument(
        "--data",
        default=str(
            DEFAULT_DATA
        ),
    )

    parser.add_argument(
        "--model",
        default=str(
            DEFAULT_MODEL
        ),
    )

    parser.add_argument(
        "--reference",
        default=str(
            DEFAULT_REFERENCE
        ),
    )

    parser.add_argument(
        "--sensor",
        default=(
            "indoor_dry_bulb_temperature"
        ),
    )

    parser.add_argument(
        "--noise-levels",
        nargs="+",
        type=float,
        default=DEFAULT_NOISE_LEVELS,
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=12345,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--scores-out",
        default=str(
            DEFAULT_SCORES_OUT
        ),
    )

    parser.add_argument(
        "--summary-out",
        default=str(
            DEFAULT_SUMMARY_OUT
        ),
    )

    parser.add_argument(
        "--auroc-out",
        default=str(
            DEFAULT_AUROC_OUT
        ),
    )

    args = parser.parse_args()

    (
        time_mean,
        safe_time_std,
        active_mask,
        threshold95,
    ) = load_trust_reference(
        args.reference,
        "p95",
    )

    (
        _,
        _,
        _,
        threshold99,
    ) = load_trust_reference(
        args.reference,
        "p99",
    )

    print("=" * 80)
    print(
        "CITYLEARN SENSOR-NOISE "
        "DISTRIBUTION SHIFT"
    )
    print("=" * 80)

    print(
        f"Sensor:       {args.sensor}"
    )

    print(
        f"Noise levels: {args.noise_levels}"
    )

    print(
        f"Random seed:  {args.random_seed}"
    )

    print(
        f"P95 OOD:      {threshold95:.9f}"
    )

    print(
        f"P99 OOD:      {threshold99:.9f}"
    )

    print()
    print("Loading IQL controller...")

    algo = load_iql_model(
        args.data,
        args.model,
    )

    print("Controller loaded.")

    all_frames = []
    summary_rows = []

    observation_names = None
    sensor_indices = None

    for sigma in args.noise_levels:

        print()
        print("-" * 80)
        print(
            f"Sensor noise σ = "
            f"{sigma:.2f}°C"
        )
        print("-" * 80)

        (
            frame,
            summary,
            names,
            indices,
        ) = evaluate_noise_level(
            algo=algo,
            schema=args.schema,
            sigma=sigma,
            random_seed=args.random_seed,
            max_steps=args.max_steps,
            time_mean=time_mean,
            safe_time_std=safe_time_std,
            active_mask=active_mask,
            threshold95=threshold95,
            threshold99=threshold99,
            sensor_name=args.sensor,
        )

        all_frames.append(
            frame
        )

        summary_rows.append(
            summary
        )

        observation_names = names
        sensor_indices = indices

        print(
            "Mean OOD score: "
            f"{summary['mean_ood_score']:.6f}"
        )

        print(
            "P99 exceedance: "
            f"{100 * summary['p99_exceedance']:.2f}%"
        )

        print(
            "Energy: "
            f"{summary['net_electricity_consumption']:.6f}"
        )

        print(
            "Worst combined discomfort: "
            f"{100 * summary['worst_combined']:.2f}%"
        )

    scores_df = pd.concat(
        all_frames,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    nominal = scores_df[
        np.isclose(
            scores_df[
                "noise_sigma_c"
            ],
            0.0,
        )
    ][
        "ood_score"
    ].to_numpy()

    if len(nominal) == 0:
        raise RuntimeError(
            "Noise levels must include 0.0 "
            "for AUROC calculation."
        )

    auroc_rows = []

    for sigma in args.noise_levels:

        if np.isclose(
            sigma,
            0.0,
        ):
            continue

        shifted = scores_df[
            np.isclose(
                scores_df[
                    "noise_sigma_c"
                ],
                sigma,
            )
        ][
            "ood_score"
        ].to_numpy()

        auroc = calculate_auroc(
            nominal,
            shifted,
        )

        nominal_mean = float(
            np.mean(nominal)
        )

        shifted_mean = float(
            np.mean(shifted)
        )

        auroc_rows.append({
            "noise_sigma_c":
                sigma,

            "nominal_mean_ood":
                nominal_mean,

            "shifted_mean_ood":
                shifted_mean,

            "shift_to_nominal_ratio":
                (
                    shifted_mean
                    / nominal_mean
                    if nominal_mean > 0.0
                    else float("nan")
                ),

            "auroc":
                auroc,
        })

    auroc_df = pd.DataFrame(
        auroc_rows
    )

    severity_corr = (
        summary_df[
            "noise_sigma_c"
        ].corr(
            summary_df[
                "mean_ood_score"
            ]
        )
    )

    scores_out = Path(
        args.scores_out
    )

    summary_out = Path(
        args.summary_out
    )

    auroc_out = Path(
        args.auroc_out
    )

    scores_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    scores_df.to_csv(
        scores_out,
        index=False,
    )

    summary_df.to_csv(
        summary_out,
        index=False,
    )

    auroc_df.to_csv(
        auroc_out,
        index=False,
    )

    print()
    print("=" * 80)
    print("SENSOR INDEX MAPPING")
    print("=" * 80)

    for index in sensor_indices:
        print(
            f"{index:02d}: "
            f"{observation_names[index]}"
        )

    print()
    print("=" * 80)
    print("SENSOR-NOISE SUMMARY")
    print("=" * 80)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print("=" * 80)
    print("SHIFT SEPARATION")
    print("=" * 80)

    print(
        auroc_df.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print(
        "Correlation between sensor-noise "
        "severity and mean OOD score: "
        f"{severity_corr:.6f}"
    )

    print()
    print("Saved:")
    print(
        f"  {scores_out}"
    )
    print(
        f"  {summary_out}"
    )
    print(
        f"  {auroc_out}"
    )


if __name__ == "__main__":
    main()