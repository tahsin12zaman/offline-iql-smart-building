from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITYLEARN_ROOT = PROJECT_ROOT / "external" / "CityLearn"

if str(CITYLEARN_ROOT) not in sys.path:
    sys.path.insert(0, str(CITYLEARN_ROOT))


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
    / "citylearn_solar_forecast_shift_scores.csv"
)

DEFAULT_SUMMARY_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_solar_forecast_shift_summary.csv"
)

DEFAULT_AUROC_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_solar_forecast_shift_auroc.csv"
)


DEFAULT_BIASES = [
    0.0,
    -0.10,
    0.10,
    -0.25,
    0.25,
    -0.50,
    0.50,
]


FORECAST_FEATURES = [
    "diffuse_solar_irradiance_predicted_1",
    "diffuse_solar_irradiance_predicted_2",
    "diffuse_solar_irradiance_predicted_3",
    "direct_solar_irradiance_predicted_1",
    "direct_solar_irradiance_predicted_2",
    "direct_solar_irradiance_predicted_3",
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
            f"{len(names)} vs {observation_dim}"
        )

    return names


def find_forecast_indices(
    observation_names,
):
    indices = []

    for feature_name in FORECAST_FEATURES:
        matches = [
            i
            for i, name in enumerate(
                observation_names
            )
            if name == feature_name
        ]

        if not matches:
            matches = [
                i
                for i, name in enumerate(
                    observation_names
                )
                if str(name).endswith(
                    feature_name
                )
            ]

        if not matches:
            raise RuntimeError(
                f"Could not find forecast "
                f"feature: {feature_name}"
            )

        indices.extend(matches)

    indices = sorted(
        set(indices)
    )

    if len(indices) != 6:
        raise RuntimeError(
            "Expected 6 solar forecast "
            f"features, found {len(indices)}: "
            f"{indices}"
        )

    return indices


def apply_forecast_bias(
    observation,
    forecast_indices,
    bias,
):
    shifted = observation.copy()

    factor = 1.0 + bias

    if factor < 0.0:
        raise ValueError(
            f"Bias {bias} gives invalid "
            f"negative scale factor."
        )

    shifted[
        forecast_indices
    ] *= factor

    shifted[
        forecast_indices
    ] = np.maximum(
        shifted[
            forecast_indices
        ],
        0.0,
    )

    return shifted


def evaluate_bias(
    algo,
    schema,
    bias,
    max_steps,
    time_mean,
    safe_time_std,
    active_mask,
    threshold95,
    threshold99,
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

        names = get_observation_names(
            env,
            len(true_obs),
        )

        forecast_indices = (
            find_forecast_indices(
                names
            )
        )

        total_reward = 0.0
        steps = 0
        rows = []

        for step in range(
            max_steps
        ):
            policy_obs = apply_forecast_bias(
                true_obs,
                forecast_indices,
                bias,
            )

            ood_score = calculate_ood_score(
                policy_obs,
                step,
                time_mean,
                safe_time_std,
                active_mask,
            )

            action = algo.predict(
                policy_obs.reshape(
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

            rows.append({
                "forecast_bias":
                    bias,

                "forecast_scale":
                    1.0 + bias,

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
            })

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
            "forecast_bias":
                bias,

            "forecast_scale":
                1.0 + bias,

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
            names,
            forecast_indices,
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
            "under biased solar forecasts."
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
        "--biases",
        nargs="+",
        type=float,
        default=DEFAULT_BIASES,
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
        "CITYLEARN SOLAR-FORECAST "
        "DISTRIBUTION SHIFT"
    )
    print("=" * 80)

    print(
        "Biases:",
        args.biases,
    )

    print(
        f"P95 OOD: {threshold95:.9f}"
    )

    print(
        f"P99 OOD: {threshold99:.9f}"
    )

    print()
    print(
        "Loading IQL controller..."
    )

    algo = load_iql_model(
        args.data,
        args.model,
    )

    print(
        "Controller loaded."
    )

    all_frames = []
    summary_rows = []

    names = None
    forecast_indices = None

    for bias in args.biases:

        print()
        print("-" * 80)

        print(
            f"Solar forecast bias = "
            f"{100.0 * bias:+.0f}%"
        )

        print("-" * 80)

        (
            frame,
            summary,
            names,
            forecast_indices,
        ) = evaluate_bias(
            algo=algo,
            schema=args.schema,
            bias=bias,
            max_steps=args.max_steps,
            time_mean=time_mean,
            safe_time_std=safe_time_std,
            active_mask=active_mask,
            threshold95=threshold95,
            threshold99=threshold99,
        )

        all_frames.append(
            frame
        )

        summary_rows.append(
            summary
        )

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

    nominal_mask = np.isclose(
        scores_df[
            "forecast_bias"
        ],
        0.0,
    )

    nominal = scores_df[
        nominal_mask
    ][
        "ood_score"
    ].to_numpy()

    if len(nominal) == 0:
        raise RuntimeError(
            "Bias list must include 0.0 "
            "for AUROC calculation."
        )

    auroc_rows = []

    for bias in args.biases:

        if np.isclose(
            bias,
            0.0,
        ):
            continue

        shifted = scores_df[
            np.isclose(
                scores_df[
                    "forecast_bias"
                ],
                bias,
            )
        ][
            "ood_score"
        ].to_numpy()

        auroc_rows.append({
            "forecast_bias":
                bias,

            "forecast_scale":
                1.0 + bias,

            "nominal_mean_ood":
                float(
                    np.mean(nominal)
                ),

            "shifted_mean_ood":
                float(
                    np.mean(shifted)
                ),

            "auroc":
                calculate_auroc(
                    nominal,
                    shifted,
                ),
        })

    auroc_df = pd.DataFrame(
        auroc_rows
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
    print(
        "CORRUPTED FORECAST FEATURES"
    )
    print("=" * 80)

    for index in forecast_indices:
        print(
            f"{index:02d}: "
            f"{names[index]}"
        )

    print()
    print("=" * 80)
    print(
        "SOLAR-FORECAST SHIFT SUMMARY"
    )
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
    print(
        "SHIFT SEPARATION"
    )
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