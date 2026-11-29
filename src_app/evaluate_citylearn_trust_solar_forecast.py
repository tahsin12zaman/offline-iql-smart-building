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
from citylearn.agents.rbc import BasicRBC

from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
    obs_to_array,
    reward_to_float,
    collect_metrics,
    get_completed_comfort_state,
    take_step,
)

from evaluate_citylearn_trust_aware import (
    calculate_ood_score,
    determine_trigger,
    get_rbc_observations,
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

DEFAULT_SUMMARY_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_forecast_summary.csv"
)

DEFAULT_DELTAS_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_trust_solar_forecast_deltas.csv"
)


BIASES = [
    0.0,
    -0.10,
    0.10,
    -0.25,
    0.25,
    -0.50,
    0.50,
]


CONTROLLERS = [
    "iql",
    "guarded",
    "trust_aware_guarded",
]


DISPLAY_NAMES = {
    "iql":
        "IQL",

    "guarded":
        "Comfort-Guarded IQL",

    "trust_aware_guarded":
        "Trust-Aware + Guardrail",
}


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
            "Observation-name count does not "
            "match observation dimension: "
            f"{len(names)} vs "
            f"{observation_dim}"
        )

    return names


def find_forecast_indices(
    names,
):
    indices = []

    for feature_name in (
        FORECAST_FEATURES
    ):
        matches = [
            i
            for i, name
            in enumerate(names)
            if name == feature_name
        ]

        if not matches:
            matches = [
                i
                for i, name
                in enumerate(names)
                if str(name).endswith(
                    feature_name
                )
            ]

        if not matches:
            raise RuntimeError(
                "Could not find forecast "
                f"feature: {feature_name}"
            )

        indices.extend(
            matches
        )

    indices = sorted(
        set(indices)
    )

    if len(indices) != 6:
        raise RuntimeError(
            "Expected exactly six solar "
            "forecast features, found "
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
            "Forecast scale cannot be "
            f"negative: {factor}"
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


def evaluate_controller(
    algo,
    schema,
    controller,
    forecast_bias,
    max_steps,
    time_mean,
    safe_time_std,
    active_mask,
    ood_threshold,
    risk_margin,
):
    env = CityLearnEnv(
        str(schema),
        central_agent=True,
    )

    rbc = BasicRBC(
        env
    )

    try:
        action_space = (
            env.action_space[0]
        )

        low = np.asarray(
            action_space.low,
            dtype=np.float32,
        )

        high = np.asarray(
            action_space.high,
            dtype=np.float32,
        )

        reset_out = env.reset()

        true_obs = obs_to_array(
            reset_out
        )

        observations_for_rbc = (
            get_rbc_observations(
                reset_out
            )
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

        cooling_indices = [
            i
            for i, name
            in enumerate(
                env.action_names[0]
            )
            if name
            == "cooling_device"
        ]

        if (
            len(cooling_indices)
            != len(env.buildings)
        ):
            raise RuntimeError(
                "Expected one cooling "
                "action per building. "
                f"Found {cooling_indices}"
            )

        total_reward = 0.0
        steps = 0

        low_trust_steps = 0
        intervention_count = 0

        intervention_by_reason = {}
        intervention_by_building = {
            i: 0
            for i in range(
                1,
                len(env.buildings) + 1,
            )
        }

        ood_scores = []

        for step in range(
            max_steps
        ):
            policy_obs = (
                apply_forecast_bias(
                    true_obs,
                    forecast_indices,
                    forecast_bias,
                )
            )

            ood_score = (
                calculate_ood_score(
                    policy_obs,
                    step,
                    time_mean,
                    safe_time_std,
                    active_mask,
                )
            )

            ood_scores.append(
                ood_score
            )

            low_trust = bool(
                ood_score
                > ood_threshold
            )

            if low_trust:
                low_trust_steps += 1

            learned_action = (
                algo.predict(
                    policy_obs.reshape(
                        1,
                        -1,
                    )
                )[0]
                .astype(
                    np.float32
                )
            )

            learned_action = np.clip(
                learned_action,
                low,
                high,
            )

            action = (
                learned_action.copy()
            )

            rbc_raw = rbc.predict(
                observations_for_rbc,
                deterministic=True,
            )

            rbc_action = np.asarray(
                rbc_raw,
                dtype=np.float32,
            ).reshape(-1)

            if (
                rbc_action.shape
                != action.shape
            ):
                raise RuntimeError(
                    "RBC/IQL action shape "
                    "mismatch: "
                    f"{rbc_action.shape} "
                    f"vs {action.shape}"
                )

            rbc_action = np.clip(
                rbc_action,
                low,
                high,
            )

            for (
                building_index,
                building,
            ) in enumerate(
                env.buildings,
                start=1,
            ):
                state = (
                    get_completed_comfort_state(
                        building
                    )
                )

                trigger, reason = (
                    determine_trigger(
                        controller,
                        low_trust,
                        state,
                        risk_margin,
                    )
                )

                if not trigger:
                    continue

                cooling_index = (
                    cooling_indices[
                        building_index - 1
                    ]
                )

                action[
                    cooling_index
                ] = rbc_action[
                    cooling_index
                ]

                intervention_count += 1

                intervention_by_building[
                    building_index
                ] += 1

                intervention_by_reason[
                    reason
                ] = (
                    intervention_by_reason
                    .get(
                        reason,
                        0,
                    )
                    + 1
                )

            action = np.clip(
                action,
                low,
                high,
            )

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

            observations_for_rbc = (
                get_rbc_observations(
                    next_obs
                )
            )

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
            ood_scores,
            dtype=float,
        )

        metrics.update({
            "controller_key":
                controller,

            "controller":
                DISPLAY_NAMES[
                    controller
                ],

            "forecast_bias":
                forecast_bias,

            "forecast_scale":
                1.0
                + forecast_bias,

            "mean_ood_score":
                float(
                    np.mean(scores)
                ),

            "p99_ood_score":
                float(
                    np.quantile(
                        scores,
                        0.99,
                    )
                ),

            "low_trust_steps":
                low_trust_steps,

            "low_trust_fraction":
                (
                    low_trust_steps
                    / steps
                    if steps
                    else float("nan")
                ),

            "intervention_count":
                intervention_count,

            "risk_margin_c":
                risk_margin,
        })

        for (
            building_index,
            count,
        ) in (
            intervention_by_building
            .items()
        ):
            metrics[
                f"building_"
                f"{building_index}"
                "_intervention_count"
            ] = count

        for reason in [
            "comfort_violation",
            "hard_guardrail_violation",
            "low_trust_and_violation",
            "low_trust_and_thermal_risk",
        ]:
            metrics[
                f"reason_{reason}"
            ] = (
                intervention_by_reason
                .get(
                    reason,
                    0,
                )
            )

        return (
            metrics,
            names,
            forecast_indices,
        )

    finally:
        env.close()


def create_deltas(
    summary,
):
    rows = []

    for bias in sorted(
        summary[
            "forecast_bias"
        ].unique()
    ):
        subset = summary[
            np.isclose(
                summary[
                    "forecast_bias"
                ],
                bias,
            )
        ]

        guarded = subset[
            subset[
                "controller_key"
            ]
            == "guarded"
        ]

        trust = subset[
            subset[
                "controller_key"
            ]
            == "trust_aware_guarded"
        ]

        if (
            len(guarded) != 1
            or len(trust) != 1
        ):
            raise RuntimeError(
                "Missing guarded/trust "
                f"rows for bias {bias}"
            )

        guarded = guarded.iloc[0]
        trust = trust.iloc[0]

        guarded_discomfort = float(
            guarded[
                "worst_building_combined_discomfort"
            ]
        )

        trust_discomfort = float(
            trust[
                "worst_building_combined_discomfort"
            ]
        )

        guarded_energy = float(
            guarded[
                "net_electricity_consumption"
            ]
        )

        trust_energy = float(
            trust[
                "net_electricity_consumption"
            ]
        )

        rows.append({
            "forecast_bias":
                bias,

            "forecast_scale":
                1.0 + bias,

            "guarded_worst_combined":
                guarded_discomfort,

            "trust_worst_combined":
                trust_discomfort,

            "comfort_absolute_reduction":
                (
                    guarded_discomfort
                    - trust_discomfort
                ),

            "comfort_relative_reduction_pct":
                (
                    100.0
                    * (
                        guarded_discomfort
                        - trust_discomfort
                    )
                    / guarded_discomfort
                    if guarded_discomfort
                    > 0.0
                    else float("nan")
                ),

            "guarded_energy":
                guarded_energy,

            "trust_energy":
                trust_energy,

            "energy_change_pct":
                (
                    100.0
                    * (
                        trust_energy
                        - guarded_energy
                    )
                    / guarded_energy
                ),

            "guarded_reward":
                float(
                    guarded[
                        "reward"
                    ]
                ),

            "trust_reward":
                float(
                    trust[
                        "reward"
                    ]
                ),

            "reward_change":
                float(
                    trust[
                        "reward"
                    ]
                    - guarded[
                        "reward"
                    ]
                ),

            "guarded_interventions":
                int(
                    guarded[
                        "intervention_count"
                    ]
                ),

            "trust_interventions":
                int(
                    trust[
                        "intervention_count"
                    ]
                ),

            "intervention_change":
                int(
                    trust[
                        "intervention_count"
                    ]
                    - guarded[
                        "intervention_count"
                    ]
                ),
        })

    return pd.DataFrame(
        rows
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate existing CityLearn "
            "trust-aware cooling controller "
            "under solar-forecast bias."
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
        "--threshold",
        choices=[
            "p95",
            "p99",
        ],
        default="p99",
    )

    parser.add_argument(
        "--risk-margin",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--summary-out",
        default=str(
            DEFAULT_SUMMARY_OUT
        ),
    )

    parser.add_argument(
        "--deltas-out",
        default=str(
            DEFAULT_DELTAS_OUT
        ),
    )

    args = parser.parse_args()

    (
        time_mean,
        safe_time_std,
        active_mask,
        ood_threshold,
    ) = load_trust_reference(
        args.reference,
        args.threshold,
    )

    print("=" * 80)
    print(
        "TRUST-AWARE CONTROLLER UNDER "
        "SOLAR-FORECAST SHIFT"
    )
    print("=" * 80)

    print(
        f"OOD threshold: "
        f"{args.threshold} = "
        f"{ood_threshold:.9f}"
    )

    print(
        f"Risk margin:   "
        f"{args.risk_margin:.2f}°C"
    )

    print(
        f"Biases:        "
        f"{BIASES}"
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

    rows = []

    names = None
    forecast_indices = None

    for bias in BIASES:

        for controller in (
            CONTROLLERS
        ):
            print()
            print("-" * 80)

            print(
                f"Forecast bias "
                f"{100 * bias:+.0f}% | "
                f"{DISPLAY_NAMES[controller]}"
            )

            print("-" * 80)

            (
                metrics,
                names,
                forecast_indices,
            ) = evaluate_controller(
                algo=algo,
                schema=args.schema,
                controller=controller,
                forecast_bias=bias,
                max_steps=args.max_steps,
                time_mean=time_mean,
                safe_time_std=safe_time_std,
                active_mask=active_mask,
                ood_threshold=ood_threshold,
                risk_margin=args.risk_margin,
            )

            rows.append(
                metrics
            )

            print(
                "Reward: "
                f"{metrics['reward']:.6f}"
            )

            print(
                "Energy: "
                f"{metrics['net_electricity_consumption']:.6f}"
            )

            print(
                "Worst combined discomfort: "
                f"{100 * metrics['worst_building_combined_discomfort']:.2f}%"
            )

            print(
                "Low trust: "
                f"{100 * metrics['low_trust_fraction']:.2f}%"
            )

            print(
                "Interventions: "
                f"{metrics['intervention_count']}"
            )

    summary = pd.DataFrame(
        rows
    )

    deltas = create_deltas(
        summary
    )

    summary_out = Path(
        args.summary_out
    )

    deltas_out = Path(
        args.deltas_out
    )

    summary_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        summary_out,
        index=False,
    )

    deltas.to_csv(
        deltas_out,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "CORRUPTED FORECAST FEATURES"
    )
    print("=" * 80)

    for index in (
        forecast_indices
    ):
        print(
            f"{index:02d}: "
            f"{names[index]}"
        )

    print()
    print("=" * 80)
    print(
        "CONTROLLER SUMMARY"
    )
    print("=" * 80)

    columns = [
        "forecast_bias",
        "controller",
        "mean_ood_score",
        "low_trust_fraction",
        "reward",
        "net_electricity_consumption",
        "worst_building_combined_discomfort",
        "intervention_count",
    ]

    print(
        summary[
            columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print("=" * 80)
    print(
        "TRUST + GUARDRAIL VS "
        "FIXED GUARDRAIL"
    )
    print("=" * 80)

    print(
        deltas.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print(
        "Saved:"
    )

    print(
        f"  {summary_out}"
    )

    print(
        f"  {deltas_out}"
    )


if __name__ == "__main__":
    main()