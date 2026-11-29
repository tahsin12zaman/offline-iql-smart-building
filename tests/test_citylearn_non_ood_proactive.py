"""Unit tests for matched temperature-only proactive cooling ablation.

No CityLearn runtime is needed: test the trigger, evidence plumbing, and
paired differences independently of the long environment rollouts.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src_app"
if not SOURCE_DIR.exists():
    # The files can also be downloaded together into a scratch directory.
    SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from evaluate_citylearn_non_ood_proactive import (
    proactive_trigger,
    evaluate_one,
    paired_comparisons,
    aggregate_paired,
)


def state(temp=25.0, upper=26.0, occupied=1.0, violation=False):
    return {
        "violation": violation,
        "occupant_count": occupied,
        "indoor_temperature": temp,
        "upper_comfort_boundary": upper,
    }


class TestProactiveTrigger(unittest.TestCase):
    def test_hard_comfort_violation_always_triggers(self):
        self.assertEqual(
            proactive_trigger("trust_aware_guarded", False, state(violation=True, occupied=0), 0.5),
            (True, "hard_guardrail_violation"),
        )

    def test_occupied_preemptive_trigger_does_not_require_ood(self):
        self.assertEqual(
            proactive_trigger("trust_aware_guarded", False, state(temp=25.6), 0.5),
            (True, "proactive_thermal_risk_no_ood"),
        )

    def test_safe_or_unoccupied_does_not_trigger(self):
        for s in (state(temp=25.5), state(temp=25.6, occupied=0)):
            self.assertEqual(proactive_trigger("trust_aware_guarded", True, s, 0.5), (False, None))

    def test_none_state_and_invalid_margin(self):
        self.assertEqual(proactive_trigger("trust_aware_guarded", False, None, 0.5), (False, None))
        with self.assertRaises(ValueError):
            proactive_trigger("trust_aware_guarded", False, state(), -1.0)


class TestIsolationAndAggregation(unittest.TestCase):
    def test_proactive_evaluation_ignores_ood_and_restores_original_functions(self):
        original_ood = lambda *args: 999.0
        original_trigger = lambda *args: (False, None)
        mocked = SimpleNamespace(calculate_ood_score=original_ood, determine_trigger=original_trigger)

        def fake_eval(**kwargs):
            score = mocked.calculate_ood_score(None)
            low_trust = score > kwargs["ood_threshold"]
            triggered, reason = mocked.determine_trigger(
                kwargs["controller"], low_trust, state(temp=25.6), 0.5,
            )
            events = ([{
                "controller_key": kwargs["controller"],
                "controller": "Trust", "reason": reason,
                "low_trust": low_trust,
            }] if triggered else [])
            trace = [{
                "controller_key": kwargs["controller"],
                "controller": "Trust", "low_trust": low_trust,
                "interventions": int(triggered),
            }]
            return ({
                "steps": 1, "intervention_count": int(triggered),
                "low_trust_steps": int(low_trust),
            }, events, trace)

        mocked.evaluate_controller = fake_eval
        metrics, events, trace = evaluate_one(
            mocked, algo=None, schema=None, scenario="Original", shift_c=0,
            controller="proactive_no_ood", max_steps=1,
            time_mean=None, safe_time_std=None, active_mask=None,
            ood_threshold=0.01, threshold_name="p99", risk_margin=0.5,
        )
        self.assertEqual(metrics["intervention_count"], 1)
        self.assertEqual(metrics["low_trust_steps"], 0)
        self.assertEqual(events[0]["reason"], "proactive_thermal_risk_no_ood")
        self.assertEqual(trace[0]["controller_key"], "proactive_no_ood")
        self.assertIs(mocked.calculate_ood_score, original_ood)
        self.assertIs(mocked.determine_trigger, original_trigger)

    def test_paired_delta_signs_and_aggregation(self):
        def sample(controller, discomfort, energy, count):
            return {
                "seed": 0, "scenario": "Original", "shift_c": 0.0,
                "controller_key": controller,
                "worst_building_combined_discomfort": discomfort,
                "worst_building_overheating_discomfort": discomfort,
                "worst_building_overcooling_discomfort": 0.0,
                "net_electricity_consumption": energy,
                "electricity_cost": energy / 10,
                "carbon_emission": energy / 2,
                "reward": -energy,
                "intervention_count": count,
            }

        runs = pd.DataFrame([
            sample("guarded", 0.5, 100, 2),
            sample("proactive_no_ood", 0.3, 150, 8),
            sample("trust_aware_guarded", 0.25, 120, 6),
        ])
        paired = paired_comparisons(runs)
        row = paired.loc[paired["baseline"] == "proactive_no_ood"].iloc[0]
        self.assertAlmostEqual(row["combined_discomfort_reduction_pct"], 100*(.3-.25)/.3)
        self.assertAlmostEqual(row["energy_change_pct"], -20)
        self.assertEqual(row["intervention_change"], -2)
        aggregate = aggregate_paired(paired)
        self.assertEqual(len(aggregate), 2)
        self.assertEqual(int(aggregate.iloc[0]["n_seeds"]), 1)


if __name__ == "__main__":
    unittest.main()
