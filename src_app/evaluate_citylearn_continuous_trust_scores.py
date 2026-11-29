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
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    SCENARIOS,
    calculate_ood_score,
)

from evaluate_citylearn_solar_forecast_shift import (
    DEFAULT_BIASES,
    apply_forecast_bias,
    find_forecast_indices,
    get_observation_names,
)


DEFAULT_OUT = (
    PROJECT_ROOT
    / "results"
    / "citylearn_continuous_trust_score_analysis.csv"
)


def calculate_global_severity(
    obs,
    timestep,
    time_mean,
    global_std,
    active_mask,
):
    """
    Calculate a continuous distribution-shift severity score.

    Unlike the original time-conditioned OOD detector, this score
    normalizes deviations using each feature's global standard
    deviation across the offline reference data.

    This produces a less aggressively saturated score while
    preserving the time-conditioned reference mean.
    """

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


def rollout(
    algo,
    schema,
    family,
    condition,
    severity_value,
    forecast_bias,
    max_steps,
    time_mean,
    safe_time_std,
    global_std,
    active_mask,
):
    env = CityLearnEnv(
        str(schema),
        central_agent=True,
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

        obs = obs_to_array(
            env.reset()
        )

        forecast_indices = None

        if forecast_bias is not None:
            names = (
                get_observation_names(
                    env,
                    len(obs),
                )
            )

            forecast_indices = (
                find_forecast_indices(
                    names
                )
            )

        ood_scores = []
        severity_scores = []

        steps = 0

        for step in range(
            max_steps
        ):
            policy_obs = (
                obs.copy()
            )

            if forecast_bias is not None:
                policy_obs = (
                    apply_forecast_bias(
                        policy_obs,
                        forecast_indices,
                        forecast_bias,
                    )
                )

            #
            # Existing time-conditioned detector.
            #
            ood_score = (
                calculate_ood_score(
                    policy_obs,
                    step,
                    time_mean,
                    safe_time_std,
                    active_mask,
                )
            )

            #
            # New continuous severity score.
            #
            severity_score = (
                calculate_global_severity(
                    policy_obs,
                    step,
                    time_mean,
                    global_std,
                    active_mask,
                )
            )

            ood_scores.append(
                ood_score
            )

            severity_scores.append(
                severity_score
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

        ood_scores = np.asarray(
            ood_scores,
            dtype=float,
        )

        severity_scores = np.asarray(
            severity_scores,
            dtype=float,
        )

        return {
            "shift_family":
                family,

            "condition":
                condition,

            "severity_value":
                severity_value,

            "steps":
                steps,

            "mean_binary_ood_score":
                float(
                    np.mean(
                        ood_scores
                    )
                ),

            "median_binary_ood_score":
                float(
                    np.median(
                        ood_scores
                    )
                ),

            "mean_global_severity":
                float(
                    np.mean(
                        severity_scores
                    )
                ),

            "std_global_severity":
                float(
                    np.std(
                        severity_scores
                    )
                ),

            "median_global_severity":
                float(
                    np.median(
                        severity_scores
                    )
                ),

            "p90_global_severity":
                float(
                    np.quantile(
                        severity_scores,
                        0.90,
                    )
                ),

            "p95_global_severity":
                float(
                    np.quantile(
                        severity_scores,
                        0.95,
                    )
                ),

            "p99_global_severity":
                float(
                    np.quantile(
                        severity_scores,
                        0.99,
                    )
                ),
        }

    finally:
        env.close()


def print_family_correlation(
    frame,
    family,
):
    subset = frame[
        frame[
            "shift_family"
        ] == family
    ].copy()

    if len(subset) < 2:
        return

    correlation = (
        subset[
            "severity_value"
        ].corr(
            subset[
                "mean_global_severity"
            ]
        )
    )

    print(
        f"{family} severity correlation: "
        f"{correlation:.6f}"
    )


def main():
    #
    # Load the existing time-conditioned
    # reference.
    #
    reference = np.load(
        DEFAULT_REFERENCE,
        allow_pickle=True,
    )

    time_mean = reference[
        "time_mean"
    ].astype(
        np.float32
    )

    safe_time_std = reference[
        "safe_time_std"
    ].astype(
        np.float32
    )

    global_std = reference[
        "global_std"
    ].astype(
        np.float32
    )

    active_mask = reference[
        "active_feature_mask"
    ].astype(
        bool
    )

    print("=" * 80)
    print(
        "CITYLEARN CONTINUOUS TRUST "
        "SCORE ANALYSIS"
    )
    print("=" * 80)

    print(
        f"Reference: "
        f"{DEFAULT_REFERENCE}"
    )

    print(
        f"Active features: "
        f"{int(active_mask.sum())}"
    )

    print()
    print(
        "Loading IQL controller..."
    )

    algo = load_iql_model(
        DEFAULT_DATA,
        DEFAULT_MODEL,
    )

    print(
        "Controller loaded."
    )

    rows = []

    #
    # ============================================================
    # Physical thermal distribution shifts.
    # ============================================================
    #
    for (
        scenario,
        shift_c,
        schema,
    ) in SCENARIOS:

        print()
        print("-" * 80)
        print(
            f"Thermal | {scenario}"
        )
        print("-" * 80)

        row = rollout(
            algo=algo,
            schema=schema,
            family="thermal",
            condition=scenario,
            severity_value=abs(
                float(
                    shift_c
                )
            ),
            forecast_bias=None,
            max_steps=719,
            time_mean=time_mean,
            safe_time_std=safe_time_std,
            global_std=global_std,
            active_mask=active_mask,
        )

        rows.append(
            row
        )

        print(
            "Existing OOD mean: "
            f"{row['mean_binary_ood_score']:.6f}"
        )

        print(
            "Global severity mean: "
            f"{row['mean_global_severity']:.6f}"
        )

    #
    # ============================================================
    # Solar-forecast observation shifts.
    # ============================================================
    #
    original_schema = (
        SCENARIOS[0][2]
    )

    for bias in DEFAULT_BIASES:

        label = (
            f"{100 * bias:+.0f}%"
        )

        print()
        print("-" * 80)
        print(
            f"Solar forecast | {label}"
        )
        print("-" * 80)

        row = rollout(
            algo=algo,
            schema=original_schema,
            family="solar_forecast",
            condition=label,
            severity_value=abs(
                float(
                    bias
                )
            ),
            forecast_bias=bias,
            max_steps=719,
            time_mean=time_mean,
            safe_time_std=safe_time_std,
            global_std=global_std,
            active_mask=active_mask,
        )

        rows.append(
            row
        )

        print(
            "Existing OOD mean: "
            f"{row['mean_binary_ood_score']:.6f}"
        )

        print(
            "Global severity mean: "
            f"{row['mean_global_severity']:.6f}"
        )

    result = pd.DataFrame(
        rows
    )

    #
    # Normalize each family relative to
    # its corresponding nominal condition.
    #
    result[
        "global_severity_minus_nominal"
    ] = np.nan

    result[
        "global_severity_ratio"
    ] = np.nan

    for family in (
        result[
            "shift_family"
        ].unique()
    ):
        mask = (
            result[
                "shift_family"
            ]
            == family
        )

        family_rows = result[
            mask
        ]

        nominal_rows = (
            family_rows[
                np.isclose(
                    family_rows[
                        "severity_value"
                    ],
                    0.0,
                )
            ]
        )

        if len(
            nominal_rows
        ) != 1:
            raise RuntimeError(
                "Expected exactly one "
                "nominal condition for "
                f"shift family '{family}'. "
                f"Found {len(nominal_rows)}."
            )

        nominal_score = float(
            nominal_rows.iloc[0][
                "mean_global_severity"
            ]
        )

        result.loc[
            mask,
            "global_severity_minus_nominal",
        ] = (
            result.loc[
                mask,
                "mean_global_severity",
            ]
            - nominal_score
        )

        if nominal_score > 0.0:
            result.loc[
                mask,
                "global_severity_ratio",
            ] = (
                result.loc[
                    mask,
                    "mean_global_severity",
                ]
                / nominal_score
            )

    #
    # Save complete analysis.
    #
    out_path = Path(
        DEFAULT_OUT
    )

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        out_path,
        index=False,
    )

    #
    # Print compact comparison.
    #
    print()
    print("=" * 80)
    print(
        "CONTINUOUS TRUST SCORE SUMMARY"
    )
    print("=" * 80)

    columns = [
        "shift_family",
        "condition",
        "severity_value",
        "mean_binary_ood_score",
        "mean_global_severity",
        "global_severity_minus_nominal",
        "global_severity_ratio",
        "p95_global_severity",
        "p99_global_severity",
    ]

    print(
        result[
            columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    #
    # Severity correlation analysis.
    #
    print()
    print("=" * 80)
    print(
        "SEVERITY CORRELATIONS"
    )
    print("=" * 80)

    print_family_correlation(
        result,
        "thermal",
    )

    print_family_correlation(
        result,
        "solar_forecast",
    )

    #
    # Extra monotonicity information.
    #
    print()
    print("=" * 80)
    print(
        "ORDERED SHIFT SEVERITY"
    )
    print("=" * 80)

    thermal = (
        result[
            result[
                "shift_family"
            ]
            == "thermal"
        ]
        .sort_values(
            "severity_value"
        )
    )

    print()
    print("Thermal:")

    print(
        thermal[
            [
                "condition",
                "severity_value",
                "mean_global_severity",
                "global_severity_minus_nominal",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    solar = (
        result[
            result[
                "shift_family"
            ]
            == "solar_forecast"
        ]
        .sort_values(
            [
                "severity_value",
                "condition",
            ]
        )
    )

    print()
    print("Solar forecast:")

    print(
        solar[
            [
                "condition",
                "severity_value",
                "mean_global_severity",
                "global_severity_minus_nominal",
            ]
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
        out_path
    )


if __name__ == "__main__":
    main()