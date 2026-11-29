"""Pure and mocked integration tests for the solar no-OOD baseline ablation."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src_app"))

from evaluate_citylearn_solar_non_ood import (
    CONTROLLERS, _extract_record_rows, aggregate_pairs, compare, evaluate_one, make_pairs, select_scenarios
)


def _metrics(comfort, energy, reward, interventions):
    return dict(
        worst_building_combined_discomfort=comfort,
        worst_building_overheating_discomfort=comfort,
        worst_building_overcooling_discomfort=0.1,
        net_electricity_consumption=energy,
        electricity_cost=2.0 * energy,
        carbon_emission=0.4 * energy,
        reward=reward,
        intervention_count=interventions,
    )


def test_comparison_signs():
    assert compare(0.9, 1.0, "reduction") == pytest.approx(10)
    assert compare(1.03, 1.0, "change") == pytest.approx(3)
    assert compare(12, 10, "difference") == 2
    assert np.isnan(compare(3, 0, "reduction"))


def test_scenario_selection():
    data = [("nominal", "Original", "schema", 0.0),
            ("thermal", "+1C", "schema", 0.0),
            ("solar_forecast", "-10%", "schema", -0.1),
            ("solar_forecast", "+10%", "schema", 0.1)]
    result = select_scenarios(data, ["Original", "+10%"])
    assert [row[1] for row in result] == ["Original", "+10%"]
    with pytest.raises(ValueError):
        select_scenarios(data, ["+25%"])


def test_proactive_forces_gate_without_detector_and_restores_score():
    def original_ood(*_a, **_kw):
        raise AssertionError("Heuristic must not calculate OOD")

    fake = SimpleNamespace(calculate_ood_score=original_ood)

    def evaluator(**kw):
        gate = fake.calculate_ood_score("observation") > kw["ood_threshold"]
        return (
            {**_metrics(0.5, 10, 10, 1),
             "steps": 3, "low_trust_fraction": float(gate), "low_trust_steps": 3},
            [{"low_trust": gate, "reason": "low_trust_and_thermal_risk", "ood_score": 9.0}],
            [{"low_trust": gate, "ood_score": 9.0}],
        )

    fake.evaluate_controller = evaluator
    metrics, events, trace = evaluate_one(
        fake, algo=None, schema=None, forecast_bias=-0.1,
        controller="proactive_no_ood", max_steps=3,
        time_mean=None, safe_time_std=None, active_mask=None,
        ood_threshold=0.001, risk_margin=0.5,
    )
    assert fake.calculate_ood_score is original_ood
    assert np.isnan(metrics["low_trust_fraction"])
    assert not metrics["detector_used"]
    assert events[0]["reason"] == "proactive_thermal_risk_no_ood"
    assert events[0]["low_trust"] is None
    assert np.isnan(trace[0]["ood_score"])


def test_real_trust_does_not_patch_scoring():
    def original_ood(*_a):
        return 10.0

    fake = SimpleNamespace(calculate_ood_score=original_ood)
    def evaluator(**kw):
        assert fake.calculate_ood_score("obs") == 10.0
        return ({**_metrics(0.5, 10, 10, 1), "steps": 3,
                 "low_trust_fraction": 1.0}, [], [])
    fake.evaluate_controller = evaluator
    result, _, _ = evaluate_one(
        fake, algo=None, schema=None, forecast_bias=-0.1,
        controller="trust_aware_guarded", max_steps=3,
        time_mean=None, safe_time_std=None, active_mask=None,
        ood_threshold=0.001, risk_margin=0.5,
    )
    assert result["detector_used"] is True


def test_paired_aggregation():
    records = []
    for seed in range(5):
        for key, comfort, energy, interventions in (
            ("guarded", 0.8, 100, 4),
            ("proactive_no_ood", 0.6, 103, 11),
            ("trust_aware_guarded", 0.54, 102, 8),
        ):
            records.append({"seed": seed, "shift_family": "solar_forecast",
                            "condition": "+10%", "forecast_bias": 0.1,
                            "controller_key": key,
                            **_metrics(comfort, energy, 30, interventions)})
    pairs = make_pairs(pd.DataFrame(records))
    summary = aggregate_pairs(pairs)
    row = summary[summary["baseline"] == "proactive_no_ood"].iloc[0]
    assert row["n_seeds"] == 5
    assert row["combined_discomfort_reduction_pct_mean"] == pytest.approx(10.0)
    assert row["energy_change_pct_mean"] == pytest.approx(100 * (102/103 - 1))
    assert row["intervention_change_mean"] == -3
    assert row["combined_discomfort_reduction_pct_ci95_halfwidth"] == pytest.approx(0)
    with pytest.raises(AssertionError):
        make_pairs(pd.DataFrame(records).iloc[1:])


def test_solar_auxiliary_dicts_are_not_misread_as_event_records():
    """Regression for the actual solar rollout API returning dict diagnostics."""
    def original_ood(*_args):
        return 10.0

    fake = SimpleNamespace(calculate_ood_score=original_ood)

    def evaluator(**kwargs):
        gate = fake.calculate_ood_score("observation") > kwargs["ood_threshold"]
        return (
            {**_metrics(0.5, 10.0, 12.0, 2), "steps": 3,
             "low_trust_fraction": float(gate)},
            {"per_building_diagnostics": "not an event list"},
            {"aggregate_diagnostics": 12.0},
        )

    fake.evaluate_controller = evaluator
    for controller in CONTROLLERS:
        metrics, events, trace = evaluate_one(
            fake, algo=None, schema=None, forecast_bias=0.1,
            controller=controller, max_steps=3,
            time_mean=None, safe_time_std=None, active_mask=None,
            ood_threshold=0.001, risk_margin=0.5,
        )
        assert metrics["controller_key"] == controller
        assert events == []
        assert trace == []
    assert fake.calculate_ood_score is original_ood


def test_only_actual_record_sequences_are_exportable():
    assert _extract_record_rows({"foo": "bar"}) == []
    assert _extract_record_rows(["foo", "bar"]) == []
    assert _extract_record_rows([{"step": 0}, {"step": 1}]) == [
        {"step": 0}, {"step": 1}
    ]
    assert _extract_record_rows(pd.DataFrame({"step": [0, 1]})) == [
        {"step": 0}, {"step": 1}
    ]
