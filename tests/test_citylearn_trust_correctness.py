"""Regression tests for CityLearn trust-aware offline RL."""

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC_APP = ROOT / "src_app"
CITYLEARN_ROOT = ROOT / "external" / "CityLearn"

for directory in (str(SRC_APP), str(CITYLEARN_ROOT)):
    if directory not in sys.path:
        sys.path.insert(0, directory)


from citylearn.citylearn import CityLearnEnv

from evaluate_citylearn_guarded_v2 import (
    obs_to_array,
)

from evaluate_citylearn_trust_aware import (
    calculate_ood_score,
    determine_trigger,
    DEFAULT_REFERENCE,
)

from evaluate_citylearn_solar_forecast_shift import (
    DEFAULT_SCHEMA,
    FORECAST_FEATURES,
    apply_forecast_bias,
    find_forecast_indices,
    get_observation_names,
)

from evaluate_citylearn_graded_trust import (
    calculate_global_severity,
    calculate_graded_margin,
)


class TestOODAndSeverity(unittest.TestCase):

    def test_time_conditioned_ood_uses_only_active_features(self):
        obs = np.array([
            1.0,
            4.0,
            100.0,
            -2.0,
        ])

        time_mean = np.zeros((2, 4))

        safe_std = np.array([
            [1.0, 2.0, 1.0, 1.0],
            [1.0, 2.0, 1.0, 1.0],
        ])

        active = np.array([
            True,
            True,
            False,
            True,
        ])

        observed = calculate_ood_score(
            obs,
            0,
            time_mean,
            safe_std,
            active,
        )

        self.assertAlmostEqual(
            observed,
            np.sqrt(3.0),
            places=7,
        )

    def test_ood_timestep_outside_reference_clamps_to_last(self):
        obs = np.array([
            3.0,
            1.0,
        ])

        time_mean = np.array([
            [0.0, 0.0],
            [2.0, 1.0],
        ])

        safe_std = np.ones((2, 2))
        active = np.array([True, True])

        a = calculate_ood_score(
            obs,
            1,
            time_mean,
            safe_std,
            active,
        )

        b = calculate_ood_score(
            obs,
            999,
            time_mean,
            safe_std,
            active,
        )

        self.assertAlmostEqual(
            a,
            b,
            places=7,
        )

    def test_global_severity_is_symmetric_and_graduated(self):
        mean = np.zeros((1, 3))

        std = np.array([
            1.0,
            2.0,
            4.0,
        ])

        active = np.ones(
            3,
            dtype=bool,
        )

        positive = np.array([
            0.1,
            0.2,
            0.4,
        ])

        negative = -positive

        p = calculate_global_severity(
            positive,
            0,
            mean,
            std,
            active,
        )

        n = calculate_global_severity(
            negative,
            0,
            mean,
            std,
            active,
        )

        p2 = calculate_global_severity(
            2 * positive,
            0,
            mean,
            std,
            active,
        )

        self.assertAlmostEqual(
            p,
            0.1,
            places=7,
        )

        self.assertAlmostEqual(
            p,
            n,
            places=7,
        )

        self.assertAlmostEqual(
            p2,
            2 * p,
            places=7,
        )

    def test_graded_margin_caps_and_never_goes_negative(self):
        self.assertEqual(
            calculate_graded_margin(
                0.0,
                5.0,
                0.75,
            ),
            0.0,
        )

        self.assertAlmostEqual(
            calculate_graded_margin(
                0.1,
                5.0,
                0.75,
            ),
            0.5,
        )

        self.assertEqual(
            calculate_graded_margin(
                0.3,
                5.0,
                0.75,
            ),
            0.75,
        )

        self.assertEqual(
            calculate_graded_margin(
                -1.0,
                5.0,
                0.75,
            ),
            0.0,
        )

    def test_saved_p99_reference_consistent_with_calibration(self):
        with np.load(DEFAULT_REFERENCE) as reference:
            scores = reference[
                "calibration_scores"
            ]

            p95 = float(
                reference["threshold_95"]
            )

            p99 = float(
                reference["threshold_99"]
            )

            mask = reference[
                "active_feature_mask"
            ]

        self.assertTrue(
            np.all(np.isfinite(scores))
        )

        self.assertLess(
            p95,
            p99,
        )

        self.assertAlmostEqual(
            p99,
            float(
                np.quantile(
                    scores,
                    0.99,
                )
            ),
            places=10,
        )

        self.assertEqual(
            int(mask.sum()),
            49,
        )


class TestInterventionTriggers(unittest.TestCase):

    def setUp(self):
        self.state = {
            "occupant_count": 1.0,
            "violation": False,
            "upper_comfort_boundary": 26.0,
            "indoor_temperature": 25.8,
        }

    def test_iql_never_intervenes(self):
        fired, reason = determine_trigger(
            "iql",
            True,
            self.state,
            0.5,
        )

        self.assertFalse(fired)
        self.assertIsNone(reason)

    def test_missing_state_never_intervenes(self):
        fired, _ = determine_trigger(
            "trust_aware_guarded",
            True,
            None,
            0.5,
        )

        self.assertFalse(fired)

    def test_hard_violation_fallback_does_not_require_low_trust(self):
        state = dict(
            self.state,
            violation=True,
            indoor_temperature=26.4,
        )

        fired, reason = determine_trigger(
            "trust_aware_guarded",
            False,
            state,
            0.5,
        )

        self.assertTrue(fired)

        self.assertEqual(
            reason,
            "hard_guardrail_violation",
        )

        guarded_fired, _ = determine_trigger(
            "guarded",
            False,
            state,
            0.5,
        )

        self.assertTrue(
            guarded_fired
        )

    def test_preemptive_fallback_requires_both_low_trust_and_risk(self):
        fired, reason = determine_trigger(
            "trust_aware_guarded",
            True,
            self.state,
            0.5,
        )

        self.assertTrue(fired)

        self.assertEqual(
            reason,
            "low_trust_and_thermal_risk",
        )

        fired_nominal, _ = determine_trigger(
            "trust_aware_guarded",
            False,
            self.state,
            0.5,
        )

        self.assertFalse(
            fired_nominal
        )

        guarded_fired, _ = determine_trigger(
            "guarded",
            True,
            self.state,
            0.5,
        )

        self.assertFalse(
            guarded_fired
        )

    def test_unoccupied_or_below_risk_boundary_does_not_preempt(self):
        empty = dict(
            self.state,
            occupant_count=0.0,
        )

        fired_empty, _ = determine_trigger(
            "trust_aware_guarded",
            True,
            empty,
            0.5,
        )

        self.assertFalse(
            fired_empty
        )

        below = dict(
            self.state,
            indoor_temperature=25.5,
        )

        fired_below, _ = determine_trigger(
            "trust_aware_guarded",
            True,
            below,
            0.5,
        )

        self.assertFalse(
            fired_below
        )


class TestSolarShiftAndCityLearn(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.env = CityLearnEnv(
            str(DEFAULT_SCHEMA),
            central_agent=True,
        )

        cls.reset_obs = obs_to_array(
            cls.env.reset()
        )

        cls.names = get_observation_names(
            cls.env,
            len(cls.reset_obs),
        )

        cls.indices = find_forecast_indices(
            cls.names
        )

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_citylearn_expected_observation_and_action_layout(self):
        self.assertEqual(
            len(self.reset_obs),
            52,
        )

        self.assertEqual(
            len(
                self.env.action_space[0].low
            ),
            9,
        )

        cooling = [
            i
            for i, name in enumerate(
                self.env.action_names[0]
            )
            if name == "cooling_device"
        ]

        self.assertEqual(
            cooling,
            [2, 5, 8],
        )

    def test_only_six_solar_forecast_features_are_selected(self):
        self.assertEqual(
            len(self.indices),
            6,
        )

        self.assertEqual(
            [
                self.names[i]
                for i in self.indices
            ],
            sorted(FORECAST_FEATURES),
        )

        self.assertFalse(
            set(self.indices)
            & {6, 10}
        )

    def test_bias_changes_only_forecasts_and_does_not_mutate_input(self):
        observation = np.arange(
            1,
            53,
            dtype=np.float32,
        )

        original = observation.copy()

        shifted = apply_forecast_bias(
            observation,
            self.indices,
            0.2,
        )

        np.testing.assert_array_equal(
            observation,
            original,
        )

        unaffected = np.ones(
            52,
            dtype=bool,
        )

        unaffected[
            self.indices
        ] = False

        np.testing.assert_array_equal(
            shifted[unaffected],
            original[unaffected],
        )

        np.testing.assert_allclose(
            shifted[self.indices],
            original[self.indices] * 1.2,
            rtol=1e-6,
        )

    def test_negative_forecast_scale_is_rejected(self):
        with self.assertRaises(
            ValueError
        ):
            apply_forecast_bias(
                self.reset_obs,
                self.indices,
                -1.1,
            )


if __name__ == "__main__":
    unittest.main()