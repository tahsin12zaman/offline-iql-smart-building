"""Paired five-seed closed-loop audit of noise-aware temporal trust in CityLearn.

The synthetic moderate measurement noise (0.1 C indoor, 0.1 C outdoor,
1% relative solar forecast) is applied ONLY to the OOD detector.
The IQL policy receives the scenario's ordinary observation and comfort
state uses the simulator. Thus this is a detector-noise ablation, not a
full noisy-sensor deployment study.

Compares Comfort-Guarded IQL to noise-aware instantaneous and 24-step
causal-mean trust-aware+guardrail control. Uses the previously established
P99 calibration protocol, with independent calibration/test noise streams.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t

from evaluate_citylearn_guarded_v2 import load_iql_model

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    SCENARIOS,
    load_trust_reference,
)

from evaluate_citylearn_noise_aware_ood import (
    NOISE_PROFILES,
    add_detector_noise,
    collect_policy_observations,
    feature_groups,
    score_trajectory,
    seeded_noise,
)

from evaluate_citylearn_temporal_onset_latency import (
    causal_rolling_mean,
)

import evaluate_citylearn_trust_solar_forecast as solar


ROOT = Path(__file__).resolve().parents[1]

ENSEMBLE_DIR = ROOT / "results" / "trust_ensemble"

RESULTS_DIR = ROOT / "results"

WINDOWS = {
    "instant_p99": 1,
    "temporal_p99_24": 24,
}

METRICS = (
    "worst_building_combined_discomfort",
    "net_electricity_consumption",
    "reward",
    "intervention_count",
    "low_trust_fraction",
)


def get_scenarios():

    original = SCENARIOS[0][2]

    hot1 = next(
        (
            schema
            for name, _, schema in SCENARIOS
            if name == "+1C"
        ),
        None,
    )

    if hot1 is None:
        raise RuntimeError(
            "Could not find '+1C' in SCENARIOS"
        )

    return [
        ("nominal", "Original", original, 0.0),
        ("thermal", "+1C", hot1, 0.0),
        ("solar_forecast", "-25%", original, -0.25),
        ("solar_forecast", "-10%", original, -0.10),
        ("solar_forecast", "+10%", original, 0.10),
        ("solar_forecast", "+25%", original, 0.25),
    ]


def calibrate_noise_aware_thresholds(
    reference,
    data_path,
    model_path,
    steps,
    calibration_replicates,
    seed,
):

    (
        time_mean,
        safe_std,
        mask,
        clean_p99,
    ) = load_trust_reference(
        reference,
        "p99",
    )

    anchor_model = load_iql_model(
        data_path,
        model_path,
    )

    nominal, names = collect_policy_observations(
        anchor_model,
        SCENARIOS[0][2],
        None,
        steps,
    )

    if len(nominal) != steps:
        raise RuntimeError(
            f"Nominal calibration rollout had "
            f"{len(nominal)} steps, expected {steps}"
        )

    groups = feature_groups(names)

    profile = NOISE_PROFILES["moderate"]

    scores = []

    for replicate in range(
        calibration_replicates
    ):

        noisy = seeded_noise(
            nominal,
            groups,
            profile,
            seed=seed,
            profile_id=1,
            partition_id=0,
            replicate=replicate,
        )

        scores.append(
            score_trajectory(
                noisy,
                time_mean,
                safe_std,
                mask,
            )
        )

    thresholds = {}

    for window in WINDOWS.values():

        calibration_scores = np.concatenate(
            [
                causal_rolling_mean(
                    s,
                    window,
                )
                for s in scores
            ]
        )

        thresholds[window] = float(
            np.quantile(
                calibration_scores,
                0.99,
            )
        )

    return (
        (time_mean, safe_std, mask),
        groups,
        profile,
        thresholds,
        clean_p99,
    )


def make_noise_aware_score(
    original_score,
    groups,
    profile,
    window,
    noise_seed,
):

    """Create a causal detector with paired random noise."""

    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                20261105,
                noise_seed,
                1,
            ]
        )
    )

    history = deque(
        maxlen=window
    )

    state = {
        "calls": 0,
        "last_step": None,
        "last_score": None,
    }

    def wrapped(
        obs,
        step,
        time_mean,
        safe_std,
        active_mask,
    ):

        step = int(step)

        if state["last_step"] is not None:

            if step == state["last_step"]:

                return state[
                    "last_score"
                ]

            if step != (
                state["last_step"] + 1
            ):

                raise RuntimeError(
                    "Detector timestep sequence invalid: "
                    f"previous={state['last_step']}, "
                    f"current={step}"
                )

        observation = np.asarray(
            obs,
            dtype=np.float32,
        ).reshape(-1)

        if observation.size != 52:
            raise RuntimeError(
                f"Expected 52 observations, "
                f"got {observation.size}"
            )

        noisy = add_detector_noise(
            observation[None, :],
            groups,
            profile,
            rng,
        )[0]

        raw_score = float(
            original_score(
                noisy,
                step,
                time_mean,
                safe_std,
                active_mask,
            )
        )

        if not np.isfinite(raw_score):
            raise RuntimeError(
                f"Nonfinite OOD score at timestep {step}"
            )

        history.append(
            raw_score
        )

        score = float(
            np.mean(history)
        )

        state["calls"] += 1

        state["last_step"] = step

        state["last_score"] = score

        return score

    return wrapped, state


def run_controller(
    algo,
    schema,
    bias,
    controller_key,
    reference_parts,
    groups,
    profile,
    thresholds,
    steps,
    noise_seed,
):

    (
        time_mean,
        safe_std,
        mask,
    ) = reference_parts

    original_score = getattr(
        solar,
        "calculate_ood_score",
        None,
    )

    if not callable(original_score):
        raise RuntimeError(
            "Solar evaluator has no module-level "
            "calculate_ood_score."
        )

    if controller_key == "guarded":

        implemented_controller = "guarded"

        window = 1

    elif controller_key in WINDOWS:

        implemented_controller = (
            "trust_aware_guarded"
        )

        window = WINDOWS[
            controller_key
        ]

    else:
        raise ValueError(
            f"Unknown controller: {controller_key}"
        )

    wrapped, audit = make_noise_aware_score(
        original_score,
        groups,
        profile,
        window,
        noise_seed,
    )

    with patch.object(
        solar,
        "calculate_ood_score",
        wrapped,
    ):

        metrics, _, _ = solar.evaluate_controller(
            algo=algo,
            schema=schema,
            controller=implemented_controller,
            forecast_bias=bias,
            max_steps=steps,
            time_mean=time_mean,
            safe_time_std=safe_std,
            active_mask=mask,
            ood_threshold=thresholds[window],
            risk_margin=0.50,
        )

    if (
        implemented_controller
        == "trust_aware_guarded"
        and audit["calls"] != steps
    ):
        raise RuntimeError(
            "OOD wrapper intercepted "
            f"{audit['calls']} scores, "
            f"expected {steps}."
        )

    for metric in METRICS:

        if metric not in metrics:

            raise RuntimeError(
                f"Missing evaluator metric: {metric}"
            )

    return (
        dict(metrics),
        audit["calls"],
    )


def paired_deltas(runs):

    indexes = [
        "shift_family",
        "condition",
        "forecast_bias",
        "seed",
    ]

    baseline = runs[
        runs["controller"] == "guarded"
    ]

    alternatives = runs[
        runs["controller"] != "guarded"
    ]

    cols = list(METRICS)

    joined = alternatives.merge(
        baseline[indexes + cols],
        on=indexes,
        how="inner",
        suffixes=("", "_guarded"),
        validate="many_to_one",
    )

    if len(joined) != len(alternatives):
        raise RuntimeError(
            "Missing matched baseline for some runs."
        )

    b = joined[
        "worst_building_combined_discomfort_guarded"
    ]

    e = joined[
        "net_electricity_consumption_guarded"
    ]

    if (
        (b <= 0).any()
        or (np.abs(e) < 1e-12).any()
    ):
        raise RuntimeError(
            "Cannot compute relative changes "
            "from zero baselines."
        )

    joined[
        "comfort_reduction_vs_guarded_pct"
    ] = (
        100.0
        * (
            b
            - joined[
                "worst_building_combined_discomfort"
            ]
        )
        / b
    )

    joined[
        "energy_change_vs_guarded_pct"
    ] = (
        100.0
        * (
            joined[
                "net_electricity_consumption"
            ]
            - e
        )
        / e
    )

    joined[
        "reward_change_vs_guarded"
    ] = (
        joined["reward"]
        - joined["reward_guarded"]
    )

    joined[
        "intervention_change_vs_guarded"
    ] = (
        joined["intervention_count"]
        - joined["intervention_count_guarded"]
    )

    return joined


def summarise_deltas(deltas):

    measures = [
        "comfort_reduction_vs_guarded_pct",
        "energy_change_vs_guarded_pct",
        "reward_change_vs_guarded",
        "intervention_change_vs_guarded",
    ]

    rows = []

    grouped = deltas.groupby(
        [
            "shift_family",
            "condition",
            "forecast_bias",
            "controller",
        ],
        sort=False,
    )

    for (
        family,
        condition,
        bias,
        controller,
    ), group in grouped:

        row = {
            "shift_family": family,
            "condition": condition,
            "forecast_bias": bias,
            "controller": controller,
            "n_seeds": len(group),
            "mean_low_trust_fraction": float(
                group[
                    "low_trust_fraction"
                ].mean()
            ),
        }

        for metric in measures:

            values = group[
                metric
            ].to_numpy(
                dtype=float
            )

            if not np.all(
                np.isfinite(values)
            ):
                raise RuntimeError(
                    f"Nonfinite paired deltas: {metric}"
                )

            mean = float(
                values.mean()
            )

            if len(values) > 1:

                ci = float(
                    t.ppf(
                        0.975,
                        len(values) - 1,
                    )
                    * values.std(ddof=1)
                    / np.sqrt(len(values))
                )

            else:
                ci = float("nan")

            row[
                f"{metric}_mean"
            ] = mean

            row[
                f"{metric}_ci95_halfwidth"
            ] = ci

        rows.append(row)

    return pd.DataFrame(rows)


def temporal_vs_instant(runs):

    """Pair temporal and instantaneous policy outcomes."""

    keys = [
        "shift_family",
        "condition",
        "forecast_bias",
        "seed",
    ]

    instant = runs[
        runs["controller"] == "instant_p99"
    ]

    temporal = runs[
        runs["controller"] == "temporal_p99_24"
    ]

    paired = temporal.merge(
        instant[
            keys + list(METRICS)
        ],
        on=keys,
        how="inner",
        suffixes=("", "_instant"),
        validate="one_to_one",
    )

    if len(paired) != len(temporal):
        raise RuntimeError(
            "Missing matched instantaneous "
            "trust result."
        )

    comfort_ref = paired[
        "worst_building_combined_discomfort_instant"
    ]

    energy_ref = paired[
        "net_electricity_consumption_instant"
    ]

    paired[
        "temporal_vs_instant_comfort_reduction_pct"
    ] = (
        100.0
        * (
            comfort_ref
            - paired[
                "worst_building_combined_discomfort"
            ]
        )
        / comfort_ref
    )

    paired[
        "temporal_vs_instant_energy_change_pct"
    ] = (
        100.0
        * (
            paired[
                "net_electricity_consumption"
            ]
            - energy_ref
        )
        / energy_ref
    )

    paired[
        "temporal_vs_instant_reward_change"
    ] = (
        paired["reward"]
        - paired["reward_instant"]
    )

    return paired


def summarise_direct(paired):

    metrics = (
        "temporal_vs_instant_comfort_reduction_pct",
        "temporal_vs_instant_energy_change_pct",
        "temporal_vs_instant_reward_change",
    )

    rows = []

    grouped = paired.groupby(
        [
            "shift_family",
            "condition",
            "forecast_bias",
        ],
        sort=False,
    )

    for (
        family,
        condition,
        bias,
    ), group in grouped:

        row = {
            "shift_family": family,
            "condition": condition,
            "forecast_bias": bias,
            "n_seeds": len(group),
        }

        for metric in metrics:

            x = group[
                metric
            ].to_numpy(
                dtype=float
            )

            row[
                metric + "_mean"
            ] = float(x.mean())

            if len(x) > 1:

                ci = float(
                    t.ppf(
                        0.975,
                        len(x) - 1,
                    )
                    * x.std(ddof=1)
                    / np.sqrt(len(x))
                )

            else:
                ci = float("nan")

            row[
                metric + "_ci95_halfwidth"
            ] = ci

        rows.append(row)

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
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
        "--seed",
        type=int,
        default=20261105,
    )

    parser.add_argument(
        "--policy-seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
    )

    args = parser.parse_args()

    if (
        not 1 <= args.steps <= 719
        or args.calibration_replicates < 2
    ):
        parser.error(
            "Use steps in 1..719 and "
            "at least 2 calibration replicates."
        )

    print(
        "NOISE-AWARE TEMPORAL TRUST: "
        "CLOSED-LOOP PAIRED EVALUATION",
        flush=True,
    )

    print(
        "Synthetic noise affects the OOD detector "
        "only; policy receives clean observations."
    )

    (
        reference_parts,
        groups,
        profile,
        thresholds,
        clean_p99,
    ) = calibrate_noise_aware_thresholds(
        DEFAULT_REFERENCE,
        DEFAULT_DATA,
        DEFAULT_MODEL,
        args.steps,
        args.calibration_replicates,
        args.seed,
    )

    print(
        f"Original clean P99: "
        f"{clean_p99:.9f}"
    )

    print(
        "Moderate profile "
        "(indoor C, outdoor C, solar relative): "
        f"{profile}"
    )

    print(
        f"Calibrated instantaneous P99: "
        f"{thresholds[1]:.6f}"
    )

    print(
        f"Calibrated 24-step P99: "
        f"{thresholds[24]:.6f}",
        flush=True,
    )

    records = []

    scenarios = get_scenarios()

    for seed in args.policy_seeds:

        model_path = (
            ENSEMBLE_DIR
            / f"citylearn_iql_seed_{seed}.d3"
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"IQL model not found: {model_path}"
            )

        model = load_iql_model(
            DEFAULT_DATA,
            model_path,
        )

        for (
            family,
            condition,
            schema,
            forecast_bias,
        ) in scenarios:

            for controller in (
                "guarded",
                "instant_p99",
                "temporal_p99_24",
            ):

                print(
                    f"seed={seed} "
                    f"{family}/{condition} "
                    f"{controller}",
                    flush=True,
                )

                metrics, detector_calls = (
                    run_controller(
                        model,
                        schema,
                        forecast_bias,
                        controller,
                        reference_parts,
                        groups,
                        profile,
                        thresholds,
                        args.steps,
                        noise_seed=(
                            args.seed + seed
                        ),
                    )
                )

                records.append({
                    **metrics,
                    "seed": seed,
                    "shift_family": family,
                    "condition": condition,
                    "forecast_bias": forecast_bias,
                    "controller": controller,
                    "detector_window": (
                        24
                        if controller == "temporal_p99_24"
                        else 1
                    ),
                    "detector_p99": thresholds[
                        24
                        if controller == "temporal_p99_24"
                        else 1
                    ],
                    "detector_calls": detector_calls,
                    "noise_profile": (
                        "moderate_detector_only"
                    ),
                })

    runs = pd.DataFrame(records)

    expected = (
        len(args.policy_seeds)
        * len(scenarios)
        * 3
    )

    if len(runs) != expected:
        raise RuntimeError(
            f"Expected {expected} runs, "
            f"got {len(runs)}"
        )

    deltas = paired_deltas(
        runs
    )

    aggregate = summarise_deltas(
        deltas
    )

    direct_runs = temporal_vs_instant(
        runs
    )

    direct_aggregate = summarise_direct(
        direct_runs
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "runs": (
            RESULTS_DIR
            / "citylearn_temporal_trust_closedloop_runs.csv"
        ),
        "deltas": (
            RESULTS_DIR
            / "citylearn_temporal_trust_closedloop_deltas.csv"
        ),
        "aggregate": (
            RESULTS_DIR
            / "citylearn_temporal_trust_closedloop_aggregate.csv"
        ),
        "temporal_vs_instant_runs": (
            RESULTS_DIR
            / "citylearn_temporal_vs_instant_runs.csv"
        ),
        "temporal_vs_instant_aggregate": (
            RESULTS_DIR
            / "citylearn_temporal_vs_instant_aggregate.csv"
        ),
    }

    runs.to_csv(
        outputs["runs"],
        index=False,
    )

    deltas.to_csv(
        outputs["deltas"],
        index=False,
    )

    aggregate.to_csv(
        outputs["aggregate"],
        index=False,
    )

    direct_runs.to_csv(
        outputs["temporal_vs_instant_runs"],
        index=False,
    )

    direct_aggregate.to_csv(
        outputs["temporal_vs_instant_aggregate"],
        index=False,
    )

    print(
        "\n" + "=" * 95
    )

    print(
        "NOISE-AWARE TEMPORAL TRUST "
        "CLOSED-LOOP RESULTS (VS GUARDED)"
    )

    print(
        "=" * 95
    )

    cols = [
        "shift_family",
        "condition",
        "controller",
        "n_seeds",
        "mean_low_trust_fraction",
        "comfort_reduction_vs_guarded_pct_mean",
        "comfort_reduction_vs_guarded_pct_ci95_halfwidth",
        "energy_change_vs_guarded_pct_mean",
        "reward_change_vs_guarded_mean",
    ]

    print(
        aggregate[cols].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    print(
        "\n" + "=" * 95
    )

    print(
        "TEMPORAL 24-STEP VS "
        "INSTANTANEOUS P99 (PAIRED SEEDS)"
    )

    print(
        "=" * 95
    )

    direct_columns = [
        "shift_family",
        "condition",
        "n_seeds",
        "temporal_vs_instant_comfort_reduction_pct_mean",
        "temporal_vs_instant_comfort_reduction_pct_ci95_halfwidth",
        "temporal_vs_instant_energy_change_pct_mean",
        "temporal_vs_instant_reward_change_mean",
    ]

    print(
        direct_aggregate[
            direct_columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    for key, path in outputs.items():

        print(
            f"Saved {key}: {path}"
        )

    print(
        "Interpret only as a detector-noise "
        "ablation on fixed CityLearn scenarios."
    )


if __name__ == "__main__":
    main()