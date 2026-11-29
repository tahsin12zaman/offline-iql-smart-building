from pathlib import Path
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

from evaluate_citylearn_trust_aware import (
    load_trust_reference,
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

ORIGINAL_SCHEMA = (
    PROJECT_ROOT
    / "external"
    / "CityLearn"
    / "data"
    / "datasets"
    / "citylearn_challenge_2023_phase_2_local_evaluation"
    / "schema.json"
)

SCENARIOS = [
    (
        "Original",
        ORIGINAL_SCHEMA,
        0.0,
    ),
    (
        "+1C",
        PROJECT_ROOT
        / "data"
        / "scenarios"
        / "hot_weather_plus1C"
        / "schema.json",
        0.0,
    ),
    (
        "+2C",
        PROJECT_ROOT
        / "data"
        / "scenarios"
        / "hot_weather_plus2C"
        / "schema.json",
        0.0,
    ),
    (
        "+3C",
        PROJECT_ROOT
        / "data"
        / "scenarios"
        / "hot_weather_plus3C"
        / "schema.json",
        0.0,
    ),
    (
        "SensorNoise_0.10C",
        ORIGINAL_SCHEMA,
        0.10,
    ),
    (
        "SensorNoise_0.50C",
        ORIGINAL_SCHEMA,
        0.50,
    ),
    (
        "SensorNoise_1.00C",
        ORIGINAL_SCHEMA,
        1.00,
    ),
]


OUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "citylearn_ood_feature_contributions.csv"
)


def observation_names(env, dim):
    names = list(
        env.observation_names[0]
    )

    if len(names) != dim:
        raise RuntimeError(
            "Observation-name count does not "
            "match observation dimension: "
            f"{len(names)} vs {dim}"
        )

    return names


def find_indices(
    names,
    feature_name,
):
    indices = [
        i
        for i, name in enumerate(names)
        if name == feature_name
    ]

    if not indices:
        indices = [
            i
            for i, name in enumerate(names)
            if str(name).endswith(
                feature_name
            )
        ]

    if not indices:
        raise RuntimeError(
            f"Feature not found: "
            f"{feature_name}"
        )

    return indices


def evaluate(
    algo,
    label,
    schema,
    noise_sigma,
    time_mean,
    safe_time_std,
    active_mask,
    max_steps=719,
    random_seed=12345,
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

        obs = obs_to_array(
            env.reset()
        )

        names = observation_names(
            env,
            len(obs),
        )

        indoor_indices = find_indices(
            names,
            "indoor_dry_bulb_temperature",
        )

        rng = np.random.default_rng(
            random_seed
        )

        sum_z2 = np.zeros(
            len(obs),
            dtype=np.float64,
        )

        sum_fraction = np.zeros(
            len(obs),
            dtype=np.float64,
        )

        max_abs_z = np.zeros(
            len(obs),
            dtype=np.float64,
        )

        steps = 0

        for step in range(max_steps):

            observed = obs.copy()

            if noise_sigma > 0.0:
                noise = rng.normal(
                    0.0,
                    noise_sigma,
                    size=len(
                        indoor_indices
                    ),
                ).astype(
                    np.float32
                )

                observed[
                    indoor_indices
                ] += noise

            t = min(
                step,
                len(time_mean) - 1,
            )

            z = (
                observed
                - time_mean[t]
            ) / safe_time_std[t]

            z = np.asarray(
                z,
                dtype=np.float64,
            )

            z[
                ~active_mask
            ] = 0.0

            z2 = np.square(
                z
            )

            total_z2 = float(
                np.sum(
                    z2[
                        active_mask
                    ]
                )
            )

            sum_z2 += z2

            if total_z2 > 0.0:
                sum_fraction += (
                    z2
                    / total_z2
                )

            max_abs_z = np.maximum(
                max_abs_z,
                np.abs(z),
            )

            action = algo.predict(
                observed.reshape(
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

            steps += 1

            if done:
                break

        rows = []

        for index, name in enumerate(
            names
        ):
            if not active_mask[index]:
                continue

            rows.append({
                "scenario":
                    label,

                "noise_sigma_c":
                    noise_sigma,

                "feature_index":
                    index,

                "feature_name":
                    name,

                "mean_z2":
                    float(
                        sum_z2[index]
                        / steps
                    ),

                "mean_contribution_fraction":
                    float(
                        sum_fraction[index]
                        / steps
                    ),

                "mean_contribution_pct":
                    float(
                        100.0
                        * sum_fraction[index]
                        / steps
                    ),

                "max_abs_z":
                    float(
                        max_abs_z[index]
                    ),
            })

        return pd.DataFrame(
            rows
        )

    finally:
        env.close()


def main():
    (
        time_mean,
        safe_time_std,
        active_mask,
        _,
    ) = load_trust_reference(
        DEFAULT_REFERENCE,
        "p99",
    )

    print("=" * 80)
    print(
        "CITYLEARN OOD FEATURE "
        "CONTRIBUTION ANALYSIS"
    )
    print("=" * 80)

    print()
    print("Loading IQL controller...")

    algo = load_iql_model(
        DEFAULT_DATA,
        DEFAULT_MODEL,
    )

    print("Controller loaded.")

    frames = []

    for (
        label,
        schema,
        noise_sigma,
    ) in SCENARIOS:

        if not Path(
            schema
        ).exists():
            raise FileNotFoundError(
                f"Missing schema: {schema}"
            )

        print()
        print("-" * 80)
        print(label)
        print("-" * 80)

        frame = evaluate(
            algo=algo,
            label=label,
            schema=schema,
            noise_sigma=noise_sigma,
            time_mean=time_mean,
            safe_time_std=safe_time_std,
            active_mask=active_mask,
        )

        frames.append(
            frame
        )

        top = (
            frame
            .sort_values(
                "mean_contribution_fraction",
                ascending=False,
            )
            .head(10)
        )

        print(
            top[
                [
                    "feature_index",
                    "feature_name",
                    "mean_z2",
                    "mean_contribution_pct",
                    "max_abs_z",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: (
                    f"{x:.6f}"
                ),
            )
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    OUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUT_PATH,
        index=False,
    )

    print()
    print("=" * 80)
    print("DOMINANT FEATURE BY SCENARIO")
    print("=" * 80)

    dominant_rows = []

    for label, group in result.groupby(
        "scenario",
        sort=False,
    ):
        row = (
            group
            .sort_values(
                "mean_contribution_fraction",
                ascending=False,
            )
            .iloc[0]
        )

        dominant_rows.append({
            "scenario":
                label,
            "feature_index":
                int(
                    row[
                        "feature_index"
                    ]
                ),
            "feature_name":
                row[
                    "feature_name"
                ],
            "mean_contribution_pct":
                row[
                    "mean_contribution_pct"
                ],
        })

    dominant = pd.DataFrame(
        dominant_rows
    )

    print(
        dominant.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print(
        f"Saved: {OUT_PATH}"
    )


if __name__ == "__main__":
    main()