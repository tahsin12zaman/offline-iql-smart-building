#!/usr/bin/env python3
"""Preliminary, leakage-aware action-risk prediction feasibility test.

Uses factual NEXT-STEP overheating outcomes after executed IQL actions.

Training:
    First 480 timesteps of Original scenario.

Validation:
    Last 239 timesteps of each scenario.

This is an exploratory predictive study, not causal evidence or
independent deployment validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = (
    ROOT
    / "results"
    / "citylearn_decision_risk_development_decisions.csv"
)

DEFAULT_OUT = (
    ROOT
    / "results"
    / "citylearn_action_risk_feasibility"
)

REQUIRED = (
    "policy_seed",
    "scenario_condition",
    "controller",
    "step",
    "building",
    "decision_occupied",
    "decision_combined_violation",
    "decision_distance_to_upper_c",
    "decision_indoor_temperature",
    "decision_cooling_setpoint",
    "decision_comfort_band",
    "proposed_cooling_action",
    "executed_cooling_action",
    "outcome_next_completed_available",
    "outcome_next_overheated",
    "decision_intervened",
)

STATE_FEATURES = (
    "decision_distance_to_upper_c",
    "decision_indoor_temperature",
    "decision_cooling_setpoint",
    "decision_comfort_band",
)

ACTION_FEATURES = STATE_FEATURES + (
    "proposed_cooling_action",
)


def load_iql_at_risk(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path)

    missing = sorted(set(REQUIRED) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required trace columns: {missing}"
        )

    rows = df.loc[
        df["controller"].eq("iql")
    ].copy()

    if len(rows) == 0:
        raise ValueError(
            "No factual IQL rows found"
        )

    if not (
        rows["decision_intervened"] == 0
    ).all():
        raise AssertionError(
            "IQL rows unexpectedly include interventions"
        )

    if not np.allclose(
        rows["proposed_cooling_action"],
        rows["executed_cooling_action"],
        rtol=0,
        atol=1e-6,
    ):
        raise AssertionError(
            "Some proposed IQL actions were not executed"
        )

    rows = rows.loc[
        rows["decision_occupied"].eq(1)
        & rows["decision_combined_violation"].eq(0)
        & rows["outcome_next_completed_available"].eq(1)
    ].copy()

    rows = rows.dropna(
        subset=[
            *ACTION_FEATURES,
            "outcome_next_overheated",
            "building",
            "step",
        ]
    )

    if not len(rows):
        raise ValueError(
            "No eligible comfortable, occupied IQL decisions"
        )

    if not rows[
        "outcome_next_overheated"
    ].isin([0, 1]).all():
        raise ValueError(
            "Overheating labels must be binary"
        )

    features = rows[
        list(ACTION_FEATURES)
    ].to_numpy(dtype=float)

    if not np.isfinite(features).all():
        raise ValueError(
            "Nonfinite decision-time predictors"
        )

    identifiers = [
        "policy_seed",
        "scenario_condition",
        "step",
        "building",
    ]

    if rows.duplicated(identifiers).any():
        raise AssertionError(
            "Repeated IQL decision identifiers"
        )

    rows["near_upper_0p5c"] = (
        rows["decision_distance_to_upper_c"]
        .lt(0.5)
        .astype(int)
    )

    return rows


def make_features(frame, include_action):

    columns = (
        ACTION_FEATURES
        if include_action
        else STATE_FEATURES
    )

    numeric = (
        frame[list(columns)]
        .astype(float)
        .reset_index(drop=True)
    )

    buildings = pd.Categorical(
        frame["building"].astype(int),
        categories=[1, 2, 3],
    )

    for building in (1, 2, 3):
        numeric[f"is_building_{building}"] = (
            buildings == building
        ).astype(float)

    return numeric.to_numpy(dtype=float)


def select_training(rows, train_end_step):

    train = rows.loc[
        rows["scenario_condition"].eq("Original")
        & rows["step"].lt(train_end_step)
    ].copy()

    if train[
        "outcome_next_overheated"
    ].nunique() != 2:
        raise RuntimeError(
            "Training set lacks both outcome classes"
        )

    return train


def binary_metrics(y, scores, predicted):

    y = np.asarray(y, dtype=int)
    predicted = np.asarray(
        predicted,
        dtype=bool,
    )

    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))

    metrics = {
        "rows": len(y),
        "new_overheat_count": int(y.sum()),
        "new_overheat_rate": float(y.mean()),
        "alert_rate": float(predicted.mean()),
        "precision": (
            tp / (tp + fp)
            if tp + fp
            else float("nan")
        ),
        "recall": (
            tp / (tp + fn)
            if tp + fn
            else float("nan")
        ),
        "false_positive_rate": (
            fp / (fp + tn)
            if fp + tn
            else float("nan")
        ),
    }

    if scores is not None:

        if len(set(y)) == 2:
            metrics["roc_auc"] = float(
                roc_auc_score(y, scores)
            )
            metrics["average_precision"] = float(
                average_precision_score(y, scores)
            )
        else:
            metrics["roc_auc"] = float("nan")
            metrics["average_precision"] = float("nan")

        metrics["brier_score"] = float(
            brier_score_loss(y, scores)
        )

    else:
        metrics["roc_auc"] = float("nan")
        metrics["average_precision"] = float("nan")
        metrics["brier_score"] = float("nan")

    return metrics


def fit_and_evaluate(rows, train_end_step=480):

    train = select_training(
        rows,
        train_end_step,
    )

    train_y = train[
        "outcome_next_overheated"
    ].astype(int).to_numpy()

    train_budget = float(
        train["near_upper_0p5c"].mean()
    )

    if train_budget <= 0 or train_budget >= 1:
        raise RuntimeError(
            "Training heuristic alert budget is invalid"
        )

    models = {}

    configurations = (
        ("current_state_only", False),
        ("state_plus_proposed_cooling", True),
    )

    for name, has_action in configurations:

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
            ),
        )

        model.fit(
            make_features(train, has_action),
            train_y,
        )

        train_probabilities = (
            model.predict_proba(
                make_features(train, has_action)
            )[:, 1]
        )

        # Select threshold using training data only.
        threshold = float(
            np.quantile(
                train_probabilities,
                1.0 - train_budget,
            )
        )

        models[name] = (
            model,
            has_action,
            threshold,
        )

    support = []
    performance = []

    for condition, group in rows.groupby(
        "scenario_condition",
        sort=False,
    ):

        test = group.loc[
            group["step"].ge(train_end_step)
        ]

        if not len(test):
            continue

        y = test[
            "outcome_next_overheated"
        ].astype(int).to_numpy()

        near = test[
            "near_upper_0p5c"
        ].astype(bool).to_numpy()

        support.append({
            "condition": condition,
            "label_group": "heldout_late_time_block",
            **binary_metrics(y, None, near),
            "cooling_action_std": float(
                test["proposed_cooling_action"].std()
            ),
            "unique_policy_seeds": int(
                test["policy_seed"].nunique()
            ),
            "distinct_weather_episodes_established": False,
        })

        performance.append({
            "condition": condition,
            "model": "proactive_temperature_rule",
            "train_alert_budget": train_budget,
            "threshold": 0.5,
            **binary_metrics(y, None, near),
        })

        for name, (
            model,
            has_action,
            threshold,
        ) in models.items():

            probabilities = model.predict_proba(
                make_features(test, has_action)
            )[:, 1]

            predictions = (
                probabilities >= threshold
            )

            performance.append({
                "condition": condition,
                "model": name,
                "train_alert_budget": train_budget,
                "threshold": threshold,
                **binary_metrics(
                    y,
                    probabilities,
                    predictions,
                ),
            })

    if not support:
        raise RuntimeError(
            "No held-out late-time observations"
        )

    config = {
        "training_condition": "Original",
        "training_time_steps": (
            f"0..{train_end_step - 1}"
        ),
        "validation_time_steps": (
            f"{train_end_step}..718"
        ),
        "training_rows": len(train),
        "training_positive": int(train_y.sum()),
        "training_heuristic_alert_budget": train_budget,
        "training_conditions_used_for_fit": [
            "Original"
        ],
        "evaluation_conditions": sorted(
            rows["scenario_condition"].unique().tolist()
        ),
        "target": (
            "Observed next-step overheating onset "
            "under executed IQL joint action"
        ),
        "eligibility": (
            "Occupied and not currently "
            "in combined comfort violation"
        ),
        "model_features_current_state": (
            list(STATE_FEATURES) + ["building"]
        ),
        "model_features_action_aware": (
            list(ACTION_FEATURES) + ["building"]
        ),
        "no_post_or_outcome_features": True,
        "grouping_warning": (
            "Policy seeds share weather and building conditions"
        ),
        "solar_warning": (
            "Solar-bias scenarios share original physical weather"
        ),
        "evaluation_type": (
            "Exploratory blocked-time feasibility"
        ),
        "causal_warning": (
            "Observational association only; "
            "no counterfactual intervention effect"
        ),
    }

    return (
        pd.DataFrame(support),
        pd.DataFrame(performance),
        config,
    )


def main(argv=None):

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--train-end-step",
        type=int,
        default=480,
    )

    args = parser.parse_args(argv)

    if not 1 <= args.train_end_step < 719:
        parser.error(
            "--train-end-step must be between 1 and 718"
        )

    if not args.input.is_file():
        parser.error(
            f"Missing input file: {args.input}"
        )

    rows = load_iql_at_risk(args.input)

    support, performance, config = (
        fit_and_evaluate(
            rows,
            args.train_end_step,
        )
    )

    paths = {
        "support": Path(
            str(args.output_prefix) + "_support.csv"
        ),
        "performance": Path(
            str(args.output_prefix) + "_performance.csv"
        ),
        "config": Path(
            str(args.output_prefix) + "_config.json"
        ),
    }

    paths["support"].parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    support.to_csv(
        paths["support"],
        index=False,
    )

    performance.to_csv(
        paths["performance"],
        index=False,
    )

    paths["config"].write_text(
        json.dumps(config, indent=2)
    )

    print(
        "\nDECISION-RISK FEASIBILITY "
        "(NOT A CONTROLLER, NOT CAUSAL)"
    )

    print(
        f"Eligible factual IQL decisions: {len(rows)}"
    )

    print(
        "Early Original training: "
        f"{config['training_rows']} rows; "
        f"positive onsets: {config['training_positive']}"
    )

    print(
        "Train-only matched alarm budget: "
        f"{config['training_heuristic_alert_budget']:.2%}"
    )

    print(
        "\nLATE-BLOCK IQL "
        "OVERHEATING-ONSET PREDICTION:"
    )

    columns = [
        "condition",
        "model",
        "rows",
        "new_overheat_rate",
        "alert_rate",
        "precision",
        "recall",
        "false_positive_rate",
        "roc_auc",
        "average_precision",
    ]

    print(
        performance[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        "\nIMPORTANT: This is exploratory "
        "prediction, not independent validation."
    )

    print(
        "IMPORTANT: Predicting risk does not prove "
        "that changing an action improves outcomes."
    )

    print("\nOutput files:")

    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
