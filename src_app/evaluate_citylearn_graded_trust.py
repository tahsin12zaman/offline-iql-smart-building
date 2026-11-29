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
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    SCENARIOS,
    calculate_ood_score,
    determine_trigger,
    get_rbc_observations,
    load_trust_reference,
)

from evaluate_citylearn_solar_forecast_shift import (
    DEFAULT_BIASES as BIASES,
    apply_forecast_bias,
    find_forecast_indices,
    get_observation_names,
)


DEFAULT_SUMMARY_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_graded_trust_summary.csv"
)

DEFAULT_COMPARISON_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_graded_trust_comparison.csv"
)


CONTROLLERS = [
    "guarded",
    "fixed_trust",
    "graded_trust",
]


DISPLAY_NAMES = {
    "guarded":
        "Comfort-Guarded IQL",

    "fixed_trust":
        "Fixed Trust-Aware + Guardrail",

    "graded_trust":
        "Graded Trust-Aware + Guardrail",
}


def calculate_global_severity(
    obs,
    timestep,
    time_mean,
    global_std,
    active_mask,
):
    if timestep >= len(time_mean):
        timestep = (
            len(time_mean) - 1
        )

    safe_global_std = np.maximum(
        global_std,
        1e-3,
    )

    z = (
        obs
        - time_mean[timestep]
    ) / safe_global_std

    z = z[
        active_mask
    ]

    return float(
        np.sqrt(
            np.mean(
                np.square(z)
            )
        )
    )


def calculate_graded_margin(
    severity,
    gain,
    max_margin,
):
    margin = (
        gain
        * severity
    )

    return float(
        np.clip(
            margin,
            0.0,
            max_margin,
        )
    )


def transform_observation(
    obs,
    forecast_bias,
    forecast_indices,
):
    if forecast_bias is None:
        return obs.copy()

    return apply_forecast_bias(
        obs,
        forecast_indices,
        forecast_bias,
    )


def evaluate_controller(
    algo,
    schema,
    shift_family,
    condition,
    severity_value,
    forecast_bias,
    controller,
    max_steps,
    time_mean,
    safe_time_std,
    global_std,
    active_mask,
    ood_threshold,
    fixed_margin,
    severity_gain,
    max_graded_margin,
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

        forecast_indices = None

        if forecast_bias is not None:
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
                "Expected one cooling_device "
                "action per building. "
                f"Found {cooling_indices}"
            )

        total_reward = 0.0
        steps = 0

        low_trust_steps = 0
        intervention_count = 0

        ood_scores = []
        severity_scores = []
        applied_margins = []

        for step in range(
            max_steps
        ):
            policy_obs = (
                transform_observation(
                    true_obs,
                    forecast_bias,
                    forecast_indices,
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

            severity = (
                calculate_global_severity(
                    policy_obs,
                    step,
                    time_mean,
                    global_std,
                    active_mask,
                )
            )

            low_trust = bool(
                ood_score
                > ood_threshold
            )

            if low_trust:
                low_trust_steps += 1

            if controller == "guarded":
                trigger_controller = (
                    "guarded"
                )

                risk_margin = 0.0

            elif controller == "fixed_trust":
                trigger_controller = (
                    "trust_aware_guarded"
                )

                risk_margin = (
                    fixed_margin
                )

            elif controller == "graded_trust":
                trigger_controller = (
                    "trust_aware_guarded"
                )

                if low_trust:
                    risk_margin = (
                        calculate_graded_margin(
                            severity,
                            severity_gain,
                            max_graded_margin,
                        )
                    )
                else:
                    risk_margin = 0.0

            else:
                raise ValueError(
                    f"Unknown controller: "
                    f"{controller}"
                )

            ood_scores.append(
                ood_score
            )

            severity_scores.append(
                severity
            )

            applied_margins.append(
                risk_margin
            )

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
                    "mismatch."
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

                trigger, _ = (
                    determine_trigger(
                        trigger_controller,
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

        severities = np.asarray(
            severity_scores,
            dtype=float,
        )

        margins = np.asarray(
            applied_margins,
            dtype=float,
        )

        low_trust_mask = (
            scores
            > ood_threshold
        )

        metrics.update({
            "shift_family":
                shift_family,

            "condition":
                condition,

            "severity_value":
                severity_value,

            "controller_key":
                controller,

            "controller":
                DISPLAY_NAMES[
                    controller
                ],

            "mean_ood_score":
                float(
                    np.mean(scores)
                ),

            "mean_global_severity":
                float(
                    np.mean(
                        severities
                    )
                ),

            "low_trust_steps":
                low_trust_steps,

            "low_trust_fraction":
                float(
                    np.mean(
                        low_trust_mask
                    )
                ),

            "mean_risk_margin":
                float(
                    np.mean(
                        margins
                    )
                ),

            "mean_risk_margin_low_trust":
                (
                    float(
                        np.mean(
                            margins[
                                low_trust_mask
                            ]
                        )
                    )
                    if np.any(
                        low_trust_mask
                    )
                    else 0.0
                ),

            "max_risk_margin":
                float(
                    np.max(
                        margins
                    )
                ),

            "intervention_count":
                intervention_count,
        })

        return metrics

    finally:
        env.close()


def percent_change(
    new_value,
    baseline_value,
):
    if baseline_value == 0.0:
        return float("nan")

    return (
        100.0
        * (
            new_value
            / baseline_value
            - 1.0
        )
    )


def percent_reduction(
    new_value,
    baseline_value,
):
    if baseline_value == 0.0:
        return float("nan")

    return (
        100.0
        * (
            baseline_value
            - new_value
        )
        / baseline_value
    )


def build_comparison(
    summary,
):
    rows = []

    grouped = summary.groupby(
        [
            "shift_family",
            "condition",
            "severity_value",
        ],
        sort=False,
    )

    for keys, group in grouped:
        (
            family,
            condition,
            severity_value,
        ) = keys

        fixed_rows = group[
            group[
                "controller_key"
            ]
            == "fixed_trust"
        ]

        graded_rows = group[
            group[
                "controller_key"
            ]
            == "graded_trust"
        ]

        guarded_rows = group[
            group[
                "controller_key"
            ]
            == "guarded"
        ]

        if (
            len(fixed_rows) != 1
            or len(graded_rows) != 1
            or len(guarded_rows) != 1
        ):
            raise RuntimeError(
                "Expected one row per "
                "controller."
            )

        fixed = (
            fixed_rows.iloc[0]
        )

        graded = (
            graded_rows.iloc[0]
        )

        guarded = (
            guarded_rows.iloc[0]
        )

        rows.append({
            "shift_family":
                family,

            "condition":
                condition,

            "severity_value":
                severity_value,

            "mean_global_severity":
                float(
                    graded[
                        "mean_global_severity"
                    ]
                ),

            "graded_mean_margin":
                float(
                    graded[
                        "mean_risk_margin_low_trust"
                    ]
                ),

            "guarded_combined":
                float(
                    guarded[
                        "worst_building_combined_discomfort"
                    ]
                ),

            "fixed_combined":
                float(
                    fixed[
                        "worst_building_combined_discomfort"
                    ]
                ),

            "graded_combined":
                float(
                    graded[
                        "worst_building_combined_discomfort"
                    ]
                ),

            "graded_vs_fixed_comfort_reduction_pct":
                percent_reduction(
                    float(
                        graded[
                            "worst_building_combined_discomfort"
                        ]
                    ),
                    float(
                        fixed[
                            "worst_building_combined_discomfort"
                        ]
                    ),
                ),

            "fixed_energy":
                float(
                    fixed[
                        "net_electricity_consumption"
                    ]
                ),

            "graded_energy":
                float(
                    graded[
                        "net_electricity_consumption"
                    ]
                ),

            "graded_vs_fixed_energy_change_pct":
                percent_change(
                    float(
                        graded[
                            "net_electricity_consumption"
                        ]
                    ),
                    float(
                        fixed[
                            "net_electricity_consumption"
                        ]
                    ),
                ),

            "fixed_reward":
                float(
                    fixed[
                        "reward"
                    ]
                ),

            "graded_reward":
                float(
                    graded[
                        "reward"
                    ]
                ),

            "graded_vs_fixed_reward_change":
                float(
                    graded[
                        "reward"
                    ]
                    - fixed[
                        "reward"
                    ]
                ),

            "fixed_interventions":
                int(
                    fixed[
                        "intervention_count"
                    ]
                ),

            "graded_interventions":
                int(
                    graded[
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
            "Evaluate graded trust-aware "
            "CityLearn control."
        )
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
        "--fixed-margin",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--severity-gain",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--max-graded-margin",
        type=float,
        default=0.75,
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
        "--comparison-out",
        default=str(
            DEFAULT_COMPARISON_OUT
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

    reference = np.load(
        args.reference,
        allow_pickle=True,
    )

    global_std = reference[
        "global_std"
    ].astype(
        np.float32
    )

    print("=" * 80)
    print(
        "CITYLEARN GRADED "
        "TRUST-AWARE CONTROL"
    )
    print("=" * 80)

    print(
        f"Threshold:      "
        f"{args.threshold} "
        f"({ood_threshold:.9f})"
    )

    print(
        f"Fixed margin:   "
        f"{args.fixed_margin:.2f}°C"
    )

    print(
        f"Severity gain:  "
        f"{args.severity_gain:.2f}"
    )

    print(
        f"Maximum margin: "
        f"{args.max_graded_margin:.2f}°C"
    )

    print(
        f"Biases:         "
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

    experiment_conditions = []

    #
    # Physical thermal shifts.
    #
    for (
        scenario,
        shift_c,
        schema,
    ) in SCENARIOS:
        experiment_conditions.append({
            "shift_family":
                "thermal",

            "condition":
                scenario,

            "severity_value":
                abs(
                    float(
                        shift_c
                    )
                ),

            "schema":
                schema,

            "forecast_bias":
                None,
        })

    #
    # Solar forecast shifts.
    #
    original_schema = (
        SCENARIOS[0][2]
    )

    for bias in BIASES:
        experiment_conditions.append({
            "shift_family":
                "solar_forecast",

            "condition":
                f"{100 * bias:+.0f}%",

            "severity_value":
                abs(
                    float(
                        bias
                    )
                ),

            "schema":
                original_schema,

            "forecast_bias":
                bias,
        })

    rows = []

    for experiment in (
        experiment_conditions
    ):
        print()
        print("#" * 80)

        print(
            f"{experiment['shift_family']} | "
            f"{experiment['condition']}"
        )

        print("#" * 80)

        for controller in (
            CONTROLLERS
        ):
            print(
                DISPLAY_NAMES[
                    controller
                ]
            )

            metrics = (
                evaluate_controller(
                    algo=algo,
                    schema=experiment[
                        "schema"
                    ],
                    shift_family=experiment[
                        "shift_family"
                    ],
                    condition=experiment[
                        "condition"
                    ],
                    severity_value=experiment[
                        "severity_value"
                    ],
                    forecast_bias=experiment[
                        "forecast_bias"
                    ],
                    controller=controller,
                    max_steps=args.max_steps,
                    time_mean=time_mean,
                    safe_time_std=safe_time_std,
                    global_std=global_std,
                    active_mask=active_mask,
                    ood_threshold=ood_threshold,
                    fixed_margin=args.fixed_margin,
                    severity_gain=args.severity_gain,
                    max_graded_margin=args.max_graded_margin,
                )
            )

            rows.append(
                metrics
            )

            print(
                "  severity: "
                f"{metrics['mean_global_severity']:.6f}"
            )

            print(
                "  low trust: "
                f"{100 * metrics['low_trust_fraction']:.2f}%"
            )

            print(
                "  mean margin: "
                f"{metrics['mean_risk_margin_low_trust']:.3f}°C"
            )

            print(
                "  energy: "
                f"{metrics['net_electricity_consumption']:.6f}"
            )

            print(
                "  worst discomfort: "
                f"{100 * metrics['worst_building_combined_discomfort']:.2f}%"
            )

            print(
                "  reward: "
                f"{metrics['reward']:.6f}"
            )

            print(
                "  interventions: "
                f"{metrics['intervention_count']}"
            )

    summary = pd.DataFrame(
        rows
    )

    comparison = (
        build_comparison(
            summary
        )
    )

    summary_path = Path(
        args.summary_out
    )

    comparison_path = Path(
        args.comparison_out
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    print()
    print("=" * 80)
    print(
        "GRADED VS FIXED TRUST"
    )
    print("=" * 80)

    columns = [
        "shift_family",
        "condition",
        "mean_global_severity",
        "graded_mean_margin",
        "fixed_combined",
        "graded_combined",
        "graded_vs_fixed_comfort_reduction_pct",
        "graded_vs_fixed_energy_change_pct",
        "graded_vs_fixed_reward_change",
        "fixed_interventions",
        "graded_interventions",
    ]

    print(
        comparison[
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
    print("SAVED")
    print("=" * 80)

    print(
        summary_path
    )

    print(
        comparison_path
    )


if __name__ == "__main__":
    main()