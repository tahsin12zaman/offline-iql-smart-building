#!/usr/bin/env python3
"""Multi-horizon factual overheating prediction, NOT action causal effect/control.

For an occupied, currently comfortable IQL decision at step t, the horizon-h
label is 1 when the building overheats in at least one completed state after
executed steps t,...,t+h-1. Subsequent IQL actions also affect those outcomes;
therefore these labels do NOT isolate the effect of the action at t.

Only complete, contiguous future windows from the same policy/condition/building
are eligible. The training window is restricted so *all its future labels*
precede the validation block (train end is exclusive); thus no boundary leakage.
The Original condition's early block is the ONLY fitting data. Late Original and
shifted blocks are exploratory evaluation on correlated weather trajectories.
Run from the project root (no CityLearn imports or model retraining required).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_citylearn_action_risk_feasibility import (
    REQUIRED, ACTION_FEATURES, make_features, binary_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "citylearn_decision_risk_development_decisions.csv"
DEFAULT_OUT = ROOT / "results" / "citylearn_multihorizon_action_risk"
GROUP = ("policy_seed", "scenario_condition", "building")
KEY = (*GROUP, "step")
VALID_MODELS = ("proactive_temperature_rule", "current_state_only", "state_plus_proposed_cooling")


def load_factual_iql(path: Path) -> pd.DataFrame:
    """Retain every IQL step before labeling: do NOT filter early safe rows."""
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing trace columns: {missing}")
    frame = frame.loc[frame["controller"].eq("iql")].copy()
    if frame.empty:
        raise ValueError("No IQL-only records")
    if frame[list(KEY)].isna().any().any():
        raise ValueError("Missing group/step identifiers")
    if frame.duplicated(list(KEY)).any():
        raise ValueError("Repeated policy/condition/building/time decision identifiers")
    if not frame["decision_intervened"].eq(0).all():
        raise ValueError("IQL-only records unexpectedly include interventions")
    if not np.allclose(frame["proposed_cooling_action"], frame["executed_cooling_action"],
                       rtol=0, atol=1e-6, equal_nan=False):
        raise ValueError("IQL proposed cooling action was not executed")
    frame = frame.sort_values(list(KEY), kind="mergesort").reset_index(drop=True)
    if not frame["outcome_next_completed_available"].isin([0, 1]).all():
        raise ValueError("Invalid next completed state availability")
    if not frame.loc[frame["outcome_next_completed_available"].eq(1),
                     "outcome_next_overheated"].isin([0, 1]).all():
        raise ValueError("Invalid factual overheating labels")
    return frame


def construct_horizon_labels(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Create labels before filtering to eligible current states.

    A label is present only if all future h observed post-action states exist,
    with consecutive timesteps in the SAME trajectory/building. No group can
    leak into another, and incomplete terminal windows are not assigned 0.
    """
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    if frame.duplicated(list(KEY)).any():
        raise ValueError("Duplicate decision identifiers")
    frame = frame.sort_values(list(KEY), kind="mergesort").copy()
    groups = frame.groupby(list(GROUP), sort=False)
    valid = pd.Series(True, index=frame.index)
    ever_overheat = pd.Series(False, index=frame.index)
    base_step = frame["step"].astype(int)
    for offset in range(horizon):
        future_step = groups["step"].shift(-offset)
        avail = groups["outcome_next_completed_available"].shift(-offset)
        future_y = groups["outcome_next_overheated"].shift(-offset)
        complete = (future_step == base_step + offset) & avail.eq(1) & future_y.isin([0, 1])
        valid &= complete.fillna(False)
        ever_overheat |= future_y.eq(1).fillna(False)
    frame[f"label_h{horizon}"] = np.where(valid, ever_overheat.astype(int), np.nan)
    frame[f"complete_h{horizon}"] = valid.astype(bool)
    return frame


def eligible_horizon_rows(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    label = f"label_h{horizon}"
    sub = frame.loc[
        frame["decision_occupied"].eq(1)
        & frame["decision_combined_violation"].eq(0)
        & frame[label].notna()
    ].copy()
    sub = sub.dropna(subset=[*ACTION_FEATURES, "building", "step"])
    if not np.isfinite(sub[list(ACTION_FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite decision-time model predictors")
    sub["near_upper_0p5c"] = sub["decision_distance_to_upper_c"].lt(.5).astype(int)
    return sub


def fit_compare(frame: pd.DataFrame, horizons=(1, 4, 8), train_end=480):
    if not (1 < train_end <= int(frame.step.max())):
        raise ValueError("Training cutoff must leave a later block")
    results, counts, improvements = [], [], []
    for h in horizons:
        all_with_labels = construct_horizon_labels(frame, h)
        rows = eligible_horizon_rows(all_with_labels, h)
        label = f"label_h{h}"
        # Last training outcome step is t+h-1; force it to be < train_end.
        early = rows.loc[rows.scenario_condition.eq("Original")
                         & (rows.step + h <= train_end)].copy()
        if early.empty or early[label].nunique() != 2:
            raise RuntimeError(f"Horizon {h}: early Original training has insufficient labels")
        y_train = early[label].astype(int).to_numpy()
        budget = float(early.near_upper_0p5c.mean())
        if not 0 < budget < 1:
            raise RuntimeError(f"Horizon {h}: invalid heuristic alert budget")
        models = {}
        for model_name, with_action in (("current_state_only", False),
                                        ("state_plus_proposed_cooling", True)):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            model.fit(make_features(early, with_action), y_train)
            p_train = model.predict_proba(make_features(early, with_action))[:, 1]
            cutoff = float(np.quantile(p_train, 1.0 - budget))
            models[model_name] = (model, with_action, cutoff)
        counts.append(dict(horizon=h, train_rows=len(early), train_positive=int(y_train.sum()),
                           train_last_decision_step=int(early.step.max()),
                           train_last_label_step=int((early.step + h - 1).max()),
                           train_alert_budget=budget, eligible_rows_total=len(rows)))
        for condition, block in rows.groupby("scenario_condition", sort=False):
            late = block.loc[block.step >= train_end]
            if late.empty:
                continue
            y_test = late[label].astype(int).to_numpy()
            baseline = binary_metrics(y_test, None, late.near_upper_0p5c.to_numpy())
            results.append(dict(horizon=h, condition=condition,
                                model="proactive_temperature_rule", threshold=.5,
                                train_alert_budget=budget, **baseline))
            per_model = {}
            for name, (model, has_action, cutoff) in models.items():
                p = model.predict_proba(make_features(late, has_action))[:, 1]
                score = binary_metrics(y_test, p, p >= cutoff)
                per_model[name] = score
                results.append(dict(horizon=h, condition=condition, model=name,
                                    threshold=cutoff, train_alert_budget=budget, **score))
            s, a = per_model["current_state_only"], per_model["state_plus_proposed_cooling"]
            improvements.append(dict(horizon=h, condition=condition, rows=len(late),
                                     new_overheat_rate=float(y_test.mean()),
                                     action_minus_state_roc_auc=a["roc_auc"] - s["roc_auc"],
                                     action_minus_state_average_precision=
                                     a["average_precision"]-s["average_precision"],
                                     action_minus_state_precision=a["precision"] - s["precision"],
                                     action_minus_state_recall=a["recall"] - s["recall"],
                                     action_minus_state_alert_rate=a["alert_rate"] - s["alert_rate"]))
    return (pd.DataFrame(counts), pd.DataFrame(results), pd.DataFrame(improvements))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-end-step", type=int, default=480)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 8])
    args = parser.parse_args(argv)
    if not args.horizons or len(set(args.horizons)) != len(args.horizons) or min(args.horizons) < 1:
        parser.error("Provide unique positive horizons")
    if not args.input.is_file():
        parser.error(f"Missing {args.input}")
    raw = load_factual_iql(args.input)
    support, perf, delta = fit_compare(raw, args.horizons, args.train_end_step)
    paths = {suffix: Path(str(args.output_prefix) + "_" + suffix + ".csv")
             for suffix in ("support", "performance", "action_gain")}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    support.to_csv(paths["support"], index=False)
    perf.to_csv(paths["performance"], index=False)
    delta.to_csv(paths["action_gain"], index=False)
    config = dict(input=str(args.input), training_condition="Original",
                  training_end_exclusive=args.train_end_step,
                  validation_start_inclusive=args.train_end_step,
                  horizons=args.horizons,
                  training_label_rule="all post-action outcomes must be before validation start",
                  target="any observed post-step overheating in the next h executed IQL steps",
                  eligible="currently occupied and no combined comfort violation",
                  features_state="current thermal state, building identity",
                  features_action="same state plus IQL proposed cooling action",
                  warning="future IQL actions contribute to multi-step labels; NOT current-action causal effect",
                  split="exploratory temporal block only; same weather across policies/solar biases",
                  final_validation="requires independent unseen weather/building trajectories")
    config_path = Path(str(args.output_prefix) + "_config.json")
    config_path.write_text(json.dumps(config, indent=2))
    print("\nMULTI-HORIZON FACTUAL IQL OVERHEATING PREDICTION (NOT CAUSAL)")
    print("Complete IQL decision rows:", len(raw))
    print("Horizon definition: ANY overheating within next 1 / 4 / 8 completed steps.")
    print("Early Original training; late time-block evaluation; never cross train/validation labels.")
    print("\nTRAINING SUPPORT")
    print(support.to_string(index=False))
    print("\nACTION-AWARE MINUS STATE-ONLY (POSITIVE AUC/AP = ACTION ADDS PREDICTIVE SIGNAL)")
    print(delta.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\nFULL MODEL COMPARISON")
    cols = ("horizon", "condition", "model", "rows", "new_overheat_rate",
            "alert_rate", "precision", "recall", "roc_auc", "average_precision")
    print(perf[list(cols)].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nCAUTION: Multi-step labels reflect subsequent actions; not causal action outcomes.")
    print("CAUTION: Same weather history across seeds and solar-bias scenarios; not independent validation.")
    for key, p in paths.items():
        print(f"  {key}: {p}")
    print(f"  config: {config_path}")


if __name__ == "__main__":
    main()
