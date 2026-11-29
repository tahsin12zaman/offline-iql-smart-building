from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITYLEARN_ROOT = PROJECT_ROOT / "external" / "CityLearn"

if str(CITYLEARN_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(CITYLEARN_ROOT),
    )


from citylearn.citylearn import CityLearnEnv

from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
    obs_to_array,
    take_step,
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

DEFAULT_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_policy_feature_sensitivity.csv"
)


def get_observation_names(
    env,
    observation_dim,
):
    names = list(
        env.observation_names[0]
    )

    if len(names) != observation_dim:
        raise RuntimeError(
            "Observation-name count does not "
            "match observation dimension: "
            f"{len(names)} vs {observation_dim}"
        )

    return names


def predict_action(
    algo,
    obs,
    low,
    high,
):
    action = algo.predict(
        obs.reshape(1, -1)
    )[0].astype(np.float32)

    return np.clip(
        action,
        low,
        high,
    )


def normalized_action(
    action,
    low,
    high,
):
    action_range = high - low

    safe_range = np.where(
        np.abs(action_range) > 1e-8,
        action_range,
        1.0,
    )

    return (
        action - low
    ) / safe_range


def rms(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(values)
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Measure local IQL action sensitivity "
            "to each CityLearn observation feature."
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
        "--perturb-std",
        type=float,
        default=0.25,
        help=(
            "Perturb each feature by plus/minus "
            "this fraction of its offline-dataset "
            "global standard deviation."
        ),
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--out",
        default=str(
            DEFAULT_OUT
        ),
    )

    args = parser.parse_args()

    data = np.load(
        args.data,
        allow_pickle=True,
    )

    dataset_obs = data[
        "observations"
    ].astype(np.float32)

    global_std = np.std(
        dataset_obs,
        axis=0,
    )

    active_mask = (
        global_std > 1e-8
    )

    print("=" * 80)
    print(
        "CITYLEARN IQL POLICY FEATURE "
        "SENSITIVITY"
    )
    print("=" * 80)

    print(
        f"Perturbation: ±{args.perturb_std:.2f} "
        "global dataset standard deviations"
    )

    print()
    print("Loading IQL controller...")

    algo = load_iql_model(
        args.data,
        args.model,
    )

    print("Controller loaded.")

    env = CityLearnEnv(
        str(args.schema),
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

        obs = obs_to_array(
            env.reset()
        )

        names = get_observation_names(
            env,
            len(obs),
        )

        action_names = list(
            env.action_names[0]
        )

        cooling_indices = [
            i
            for i, name
            in enumerate(action_names)
            if name == "cooling_device"
        ]

        if not cooling_indices:
            raise RuntimeError(
                "No cooling_device action "
                "dimensions found."
            )

        print()
        print(
            "Cooling action indices:",
            cooling_indices,
        )

        dimensions = len(obs)

        overall_sum = np.zeros(
            dimensions,
            dtype=np.float64,
        )

        cooling_sum = np.zeros(
            dimensions,
            dtype=np.float64,
        )

        max_action_sum = np.zeros(
            dimensions,
            dtype=np.float64,
        )

        valid_count = np.zeros(
            dimensions,
            dtype=np.int64,
        )

        steps = 0

        for step in range(
            args.max_steps
        ):
            baseline_action = (
                predict_action(
                    algo,
                    obs,
                    low,
                    high,
                )
            )

            baseline_norm = (
                normalized_action(
                    baseline_action,
                    low,
                    high,
                )
            )

            for feature_index in range(
                dimensions
            ):
                if not active_mask[
                    feature_index
                ]:
                    continue

                delta = float(
                    args.perturb_std
                    * global_std[
                        feature_index
                    ]
                )

                if (
                    not np.isfinite(delta)
                    or delta <= 0.0
                ):
                    continue

                plus_obs = obs.copy()
                minus_obs = obs.copy()

                plus_obs[
                    feature_index
                ] += delta

                minus_obs[
                    feature_index
                ] -= delta

                plus_action = (
                    predict_action(
                        algo,
                        plus_obs,
                        low,
                        high,
                    )
                )

                minus_action = (
                    predict_action(
                        algo,
                        minus_obs,
                        low,
                        high,
                    )
                )

                plus_norm = (
                    normalized_action(
                        plus_action,
                        low,
                        high,
                    )
                )

                minus_norm = (
                    normalized_action(
                        minus_action,
                        low,
                        high,
                    )
                )

                plus_delta = (
                    plus_norm
                    - baseline_norm
                )

                minus_delta = (
                    minus_norm
                    - baseline_norm
                )

                overall_effect = 0.5 * (
                    rms(
                        plus_delta
                    )
                    + rms(
                        minus_delta
                    )
                )

                cooling_effect = 0.5 * (
                    rms(
                        plus_delta[
                            cooling_indices
                        ]
                    )
                    + rms(
                        minus_delta[
                            cooling_indices
                        ]
                    )
                )

                max_effect = 0.5 * (
                    float(
                        np.max(
                            np.abs(
                                plus_delta
                            )
                        )
                    )
                    +
                    float(
                        np.max(
                            np.abs(
                                minus_delta
                            )
                        )
                    )
                )

                overall_sum[
                    feature_index
                ] += overall_effect

                cooling_sum[
                    feature_index
                ] += cooling_effect

                max_action_sum[
                    feature_index
                ] += max_effect

                valid_count[
                    feature_index
                ] += 1

            next_obs, _, done, _ = (
                take_step(
                    env,
                    baseline_action,
                )
            )

            obs = obs_to_array(
                next_obs
            )

            steps += 1

            if done:
                break

        rows = []

        for index, name in enumerate(
            names
        ):
            count = int(
                valid_count[index]
            )

            if count == 0:
                continue

            rows.append({
                "feature_index":
                    index,

                "feature_name":
                    name,

                "global_std":
                    float(
                        global_std[index]
                    ),

                "perturbation":
                    float(
                        args.perturb_std
                        * global_std[index]
                    ),

                "evaluated_steps":
                    count,

                "mean_action_sensitivity":
                    float(
                        overall_sum[index]
                        / count
                    ),

                "mean_cooling_action_sensitivity":
                    float(
                        cooling_sum[index]
                        / count
                    ),

                "mean_max_action_dimension_change":
                    float(
                        max_action_sum[index]
                        / count
                    ),
            })

        result = pd.DataFrame(
            rows
        )

        result = result.sort_values(
            "mean_cooling_action_sensitivity",
            ascending=False,
        ).reset_index(
            drop=True
        )

        out_path = Path(
            args.out
        )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.to_csv(
            out_path,
            index=False,
        )

        print()
        print("=" * 80)
        print(
            "TOP FEATURES BY COOLING-ACTION "
            "SENSITIVITY"
        )
        print("=" * 80)

        print(
            result.head(20)[
                [
                    "feature_index",
                    "feature_name",
                    "global_std",
                    "perturbation",
                    "mean_action_sensitivity",
                    "mean_cooling_action_sensitivity",
                    "mean_max_action_dimension_change",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: (
                    f"{x:.8f}"
                ),
            )
        )

        print()
        print("=" * 80)
        print(
            "TOP FEATURES BY OVERALL "
            "ACTION SENSITIVITY"
        )
        print("=" * 80)

        overall = result.sort_values(
            "mean_action_sensitivity",
            ascending=False,
        )

        print(
            overall.head(20)[
                [
                    "feature_index",
                    "feature_name",
                    "mean_action_sensitivity",
                    "mean_cooling_action_sensitivity",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: (
                    f"{x:.8f}"
                ),
            )
        )

        print()
        print(
            f"Saved: {out_path}"
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()