"""Causal temporal aggregation of noise-aware CityLearn OOD scores.

Synthetic noise affects only the OOD detector.
The IQL policy and CityLearn environment receive uncorrupted
scenario observations.

Window comparisons are exploratory, not held-out model selection.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

for folder in (
    ROOT / "src_app",
    ROOT / "external" / "CityLearn",
):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
)

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    SCENARIOS,
    load_trust_reference,
)

from evaluate_citylearn_noise_aware_ood import (
    NOISE_PROFILES,
    SOLAR_BIASES,
    feature_groups,
    collect_policy_observations,
    score_trajectory,
    seeded_noise,
)


WINDOWS = (1, 6, 24)


def causal_rolling_mean(scores, window):
    """Average current and past scores without future information."""

    if window < 1:
        raise ValueError(
            "Window must be positive."
        )

    values = np.asarray(
        scores,
        dtype=np.float64,
    )

    cumulative = np.concatenate(
        (
            [0.0],
            np.cumsum(values),
        )
    )

    endpoints = np.arange(
        1,
        len(values) + 1,
    )

    starts = np.maximum(
        0,
        endpoints - window,
    )

    return (
        cumulative[endpoints]
        - cumulative[starts]
    ) / (
        endpoints - starts
    )


def get_noisy_scores(
    trajectory,
    groups,
    profile,
    *,
    seed,
    profile_id,
    partition_id,
    replicates,
    time_mean,
    safe_std,
    mask,
):
    runs = []

    for rep in range(replicates):

        noisy = seeded_noise(
            trajectory,
            groups,
            profile,
            seed=seed,
            profile_id=profile_id,
            partition_id=partition_id,
            replicate=rep,
        )

        scores = score_trajectory(
            noisy,
            time_mean,
            safe_std,
            mask,
        )

        runs.append(scores)

    return runs


def calculate_auroc(
    nominal_scores,
    shifted_scores,
):
    labels = np.concatenate(
        (
            np.zeros(
                len(nominal_scores),
                dtype=np.int8,
            ),
            np.ones(
                len(shifted_scores),
                dtype=np.int8,
            ),
        )
    )

    scores = np.concatenate(
        (
            nominal_scores,
            shifted_scores,
        )
    )

    return float(
        roc_auc_score(
            labels,
            scores,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=719,
    )

    parser.add_argument(
        "--calibration-replicates",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--test-replicates",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261105,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=(
            ROOT
            / "results"
            / "citylearn_temporal_ood_validation.csv"
        ),
    )

    args = parser.parse_args()

    if not 1 <= args.steps <= 719:
        parser.error(
            "--steps must be between 1 and 719."
        )

    if (
        args.calibration_replicates < 2
        or args.test_replicates < 1
    ):
        parser.error(
            "Use at least two calibration "
            "replicates and one test replicate."
        )

    (
        time_mean,
        safe_std,
        mask,
        _,
    ) = load_trust_reference(
        args.reference,
        "p99",
    )

    print("=" * 80)
    print(
        "TEMPORAL NOISE-AWARE OOD EVALUATION"
    )
    print("=" * 80)

    print(
        f"Windows: {WINDOWS}"
    )

    print(
        "Loading IQL controller..."
    )

    algo = load_iql_model(
        args.data,
        args.model,
    )

    scenarios = [
        (
            "nominal",
            "Original",
            SCENARIOS[0][2],
            None,
        )
    ]

    scenarios += [
        (
            "thermal",
            name,
            schema,
            None,
        )
        for name, _, schema
        in SCENARIOS[1:]
    ]

    scenarios += [
        (
            "solar_forecast",
            f"{bias:+.0%}",
            SCENARIOS[0][2],
            bias,
        )
        for bias in SOLAR_BIASES
    ]

    trajectories = {}

    names = None

    for (
        family,
        condition,
        schema,
        bias,
    ) in scenarios:

        print(
            f"Collecting {family}: "
            f"{condition}",
            flush=True,
        )

        (
            observations,
            current_names,
        ) = collect_policy_observations(
            algo,
            schema,
            bias,
            args.steps,
        )

        if len(observations) != args.steps:
            raise RuntimeError(
                "Unexpected trajectory length: "
                f"{family}, {condition}"
            )

        if names is None:
            names = current_names

        elif names != current_names:
            raise RuntimeError(
                "Observation layout changed: "
                f"{family}, {condition}"
            )

        trajectories[
            (family, condition)
        ] = observations

    groups = feature_groups(
        names
    )

    nominal = trajectories[
        ("nominal", "Original")
    ]

    rows = []

    for profile_id, (
        profile_name,
        profile,
    ) in enumerate(
        NOISE_PROFILES.items()
    ):

        # Calibration and evaluation use
        # separate random-noise partitions.

        calibration = get_noisy_scores(
            nominal,
            groups,
            profile,
            seed=args.seed,
            profile_id=profile_id,
            partition_id=0,
            replicates=args.calibration_replicates,
            time_mean=time_mean,
            safe_std=safe_std,
            mask=mask,
        )

        nominal_test = get_noisy_scores(
            nominal,
            groups,
            profile,
            seed=args.seed,
            profile_id=profile_id,
            partition_id=1,
            replicates=args.test_replicates,
            time_mean=time_mean,
            safe_std=safe_std,
            mask=mask,
        )

        # Each temporal window gets its own
        # P99 calibration on nominal data.

        thresholds = {}

        for window in WINDOWS:

            calibration_flat = np.concatenate(
                [
                    causal_rolling_mean(
                        scores,
                        window,
                    )
                    for scores in calibration
                ]
            )

            thresholds[window] = float(
                np.quantile(
                    calibration_flat,
                    0.99,
                )
            )

        print()

        print(
            f"Profile: {profile_name}"
        )

        for window in WINDOWS:
            print(
                f"  {window:2d}-step P99: "
                f"{thresholds[window]:.6f}"
            )

        for (
            family,
            condition,
            _,
            _,
        ) in scenarios:

            trajectory = trajectories[
                (family, condition)
            ]

            if family == "nominal":
                shifted_test = nominal_test

            else:
                shifted_test = get_noisy_scores(
                    trajectory,
                    groups,
                    profile,
                    seed=args.seed,
                    profile_id=profile_id,
                    partition_id=1,
                    replicates=args.test_replicates,
                    time_mean=time_mean,
                    safe_std=safe_std,
                    mask=mask,
                )

            for window in WINDOWS:

                nominal_flat = np.concatenate(
                    [
                        causal_rolling_mean(
                            scores,
                            window,
                        )
                        for scores in nominal_test
                    ]
                )

                shifted_flat = np.concatenate(
                    [
                        causal_rolling_mean(
                            scores,
                            window,
                        )
                        for scores in shifted_test
                    ]
                )

                threshold = thresholds[
                    window
                ]

                nominal_alert = float(
                    np.mean(
                        nominal_flat
                        > threshold
                    )
                )

                shifted_alert = float(
                    np.mean(
                        shifted_flat
                        > threshold
                    )
                )

                if family == "nominal":
                    auroc = float("nan")

                else:
                    auroc = calculate_auroc(
                        nominal_flat,
                        shifted_flat,
                    )

                rows.append({
                    "noise_profile":
                        profile_name,

                    "shift_family":
                        family,

                    "condition":
                        condition,

                    "window_steps":
                        window,

                    "calibrated_p99":
                        threshold,

                    "nominal_alert_fraction":
                        nominal_alert,

                    "shift_alert_fraction":
                        shifted_alert,

                    "auroc_vs_noisy_nominal":
                        auroc,

                    "calibration_replicates":
                        args.calibration_replicates,

                    "test_replicates":
                        args.test_replicates,
                })

    results = pd.DataFrame(
        rows
    )

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        args.out,
        index=False,
    )

    # Compact comparison of 1-, 6-, and
    # 24-step alert fractions.

    comparison = results.pivot_table(
        index=[
            "noise_profile",
            "shift_family",
            "condition",
        ],
        columns="window_steps",
        values="shift_alert_fraction",
        aggfunc="first",
    ).reset_index()

    comparison = comparison.rename(
        columns={
            1: "alert_1step",
            6: "alert_6step",
            24: "alert_24step",
        }
    )

    auroc24 = results[
        results["window_steps"] == 24
    ][
        [
            "noise_profile",
            "shift_family",
            "condition",
            "auroc_vs_noisy_nominal",
        ]
    ].rename(
        columns={
            "auroc_vs_noisy_nominal":
                "auroc_24step",
        }
    )

    comparison = comparison.merge(
        auroc24,
        on=[
            "noise_profile",
            "shift_family",
            "condition",
        ],
        how="left",
    )

    print()
    print("=" * 80)
    print(
        "TEMPORAL NOISE-AWARE OOD COMPARISON"
    )
    print("=" * 80)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.5f}"
            ),
        )
    )

    print()
    print(
        f"Saved: {args.out}"
    )

    print(
        "Each temporal window uses "
        "its own calibrated nominal P99."
    )

    print(
        "Synthetic noise affects only "
        "the detector, not the policy."
    )

    print(
        "Window-size comparisons are "
        "exploratory."
    )


if __name__ == "__main__":
    main()