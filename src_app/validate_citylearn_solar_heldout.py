from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
)

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_REFERENCE,
    load_trust_reference,
)

from evaluate_citylearn_trust_solar_forecast import (
    DEFAULT_SCHEMA,
    evaluate_controller,
)

from evaluate_citylearn_trust_solar_multiseed import (
    build_seed_deltas,
    aggregate_deltas,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENSEMBLE_DIR = (
    PROJECT_ROOT
    / "results"
    / "trust_ensemble"
)

RESULTS_DIR = PROJECT_ROOT / "results"

# Not used in previous solar-controller experiments.
HELDOUT_BIASES = [
    -0.35,
    -0.15,
    -0.05,
    0.00,
    0.05,
    0.15,
    0.35,
]

CONTROLLERS = [
    "guarded",
    "trust_aware_guarded",
]

MAX_STEPS = 719
RISK_MARGIN = 0.50
THRESHOLD_TYPE = "p99"


def main():
    model_paths = sorted(
        ENSEMBLE_DIR.glob(
            "citylearn_iql_seed_*.d3"
        )
    )

    if len(model_paths) != 5:
        raise RuntimeError(
            "Expected exactly five IQL models; "
            f"found {len(model_paths)}."
        )

    (
        time_mean,
        safe_time_std,
        active_mask,
        ood_threshold,
    ) = load_trust_reference(
        DEFAULT_REFERENCE,
        THRESHOLD_TYPE,
    )

    print("=" * 78)
    print("HELD-OUT SOLAR FORECAST VALIDATION")
    print("=" * 78)

    print(f"Models: {len(model_paths)}")
    print(f"Biases: {HELDOUT_BIASES}")
    print(f"OOD threshold: {ood_threshold:.9f}")
    print(f"Risk margin: {RISK_MARGIN:.2f} C")

    run_rows = []

    for model_path in model_paths:
        seed = int(
            model_path.stem.split("_seed_")[-1]
        )

        print()
        print(f"{'=' * 30} SEED {seed} {'=' * 30}")

        algo = load_iql_model(
            DEFAULT_DATA,
            model_path,
        )

        for bias in HELDOUT_BIASES:
            for controller in CONTROLLERS:

                print(
                    f"Seed {seed} | "
                    f"Bias {100 * bias:+.0f}% | "
                    f"{controller}"
                )

                (
                    metrics,
                    _,
                    _,
                ) = evaluate_controller(
                    algo=algo,
                    schema=DEFAULT_SCHEMA,
                    controller=controller,
                    forecast_bias=bias,
                    max_steps=MAX_STEPS,
                    time_mean=time_mean,
                    safe_time_std=safe_time_std,
                    active_mask=active_mask,
                    ood_threshold=ood_threshold,
                    risk_margin=RISK_MARGIN,
                )

                metrics["seed"] = seed

                run_rows.append(metrics)

    runs = pd.DataFrame(run_rows)

    expected_runs = (
        len(model_paths)
        * len(HELDOUT_BIASES)
        * len(CONTROLLERS)
    )

    if len(runs) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs, "
            f"found {len(runs)}."
        )

    # Reuse the previously established
    # paired-seed comparison protocol.
    deltas = build_seed_deltas(runs)

    aggregate = aggregate_deltas(deltas)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs_path = (
        RESULTS_DIR
        / "citylearn_solar_heldout_runs.csv"
    )

    deltas_path = (
        RESULTS_DIR
        / "citylearn_solar_heldout_deltas.csv"
    )

    aggregate_path = (
        RESULTS_DIR
        / "citylearn_solar_heldout_aggregate.csv"
    )

    runs.to_csv(
        runs_path,
        index=False,
    )

    deltas.to_csv(
        deltas_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    print()
    print("=" * 78)
    print("HELD-OUT SOLAR VALIDATION RESULTS")
    print("=" * 78)

    columns = [
        "forecast_bias",
        "n_seeds",
        "combined_discomfort_reduction_pct_mean",
        "combined_discomfort_reduction_pct_ci95_halfwidth",
        "energy_change_pct_mean",
        "energy_change_pct_ci95_halfwidth",
        "reward_change_mean",
        "reward_change_ci95_halfwidth",
        "intervention_change_mean",
    ]

    print(
        aggregate[columns].sort_values(
            "forecast_bias"
        ).to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print()
    print("=" * 78)
    print("VALIDATION CHECKS")
    print("=" * 78)

    shifted = aggregate[
        ~np.isclose(
            aggregate["forecast_bias"],
            0.0,
        )
    ].copy()

    comfort_lower = (
        shifted[
            "combined_discomfort_reduction_pct_mean"
        ]
        -
        shifted[
            "combined_discomfort_reduction_pct_ci95_halfwidth"
        ]
    )

    energy_upper = (
        shifted[
            "energy_change_pct_mean"
        ]
        +
        shifted[
            "energy_change_pct_ci95_halfwidth"
        ]
    )

    print(
        "Shifted conditions with positive "
        "95% comfort CI lower bound:",
        int(np.sum(comfort_lower > 0)),
        "/",
        len(shifted),
    )

    print(
        "Shifted conditions whose 95% "
        "energy CI upper bound is below zero:",
        int(np.sum(energy_upper < 0)),
        "/",
        len(shifted),
    )

    print()
    print("Saved:")
    print(runs_path)
    print(deltas_path)
    print(aggregate_path)


if __name__ == "__main__":
    main()