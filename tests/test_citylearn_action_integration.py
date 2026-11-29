"""Integration audit for trust-aware CityLearn control actions."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

for directory in [
    ROOT / "src_app",
    ROOT / "external" / "CityLearn",
]:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


import evaluate_citylearn_trust_solar_forecast as solar

from evaluate_citylearn_guarded_v2 import (
    load_iql_model,
)

from evaluate_citylearn_trust_aware import (
    DEFAULT_DATA,
    DEFAULT_MODEL,
    DEFAULT_REFERENCE,
    load_trust_reference,
)


class TestCityLearnActionIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.algo = load_iql_model(
            DEFAULT_DATA,
            DEFAULT_MODEL,
        )

        (
            cls.time_mean,
            cls.safe_time_std,
            cls.active_mask,
            cls.ood_threshold,
        ) = load_trust_reference(
            DEFAULT_REFERENCE,
            "p99",
        )

    def audit_controller(self, controller):

        original_rbc = solar.BasicRBC
        original_trigger = solar.determine_trigger
        original_take_step = solar.take_step

        audit = {
            "learned_actions": [],
            "rbc_actions": [],
            "triggers": [],
            "audited_steps": 0,
            "audited_interventions": 0,
        }

        class AuditedAlgorithm:

            def __init__(self, base_algo):
                self.base_algo = base_algo

            def predict(self, observations):
                predicted = self.base_algo.predict(
                    observations
                )

                action = np.asarray(
                    predicted[0],
                    dtype=np.float32,
                ).copy()

                audit[
                    "learned_actions"
                ].append(action)

                return predicted

        class AuditedRBC:

            def __init__(self, env):
                self.base_rbc = original_rbc(
                    env
                )

            def predict(
                self,
                observations,
                deterministic=True,
            ):
                predicted = self.base_rbc.predict(
                    observations,
                    deterministic=deterministic,
                )

                action = np.asarray(
                    predicted,
                    dtype=np.float32,
                ).reshape(-1).copy()

                audit[
                    "rbc_actions"
                ].append(action)

                return predicted

        def audited_trigger(
            controller_name,
            low_trust,
            state,
            risk_margin,
        ):
            trigger, reason = original_trigger(
                controller_name,
                low_trust,
                state,
                risk_margin,
            )

            audit[
                "triggers"
            ].append(bool(trigger))

            return trigger, reason

        def audited_take_step(env, action):

            self.assertEqual(
                len(audit["learned_actions"]),
                1,
            )

            self.assertEqual(
                len(audit["rbc_actions"]),
                1,
            )

            self.assertEqual(
                len(audit["triggers"]),
                len(env.buildings),
            )

            action_space = env.action_space[0]

            low = np.asarray(
                action_space.low,
                dtype=np.float32,
            )

            high = np.asarray(
                action_space.high,
                dtype=np.float32,
            )

            learned = np.clip(
                audit["learned_actions"][0],
                low,
                high,
            )

            rbc = np.clip(
                audit["rbc_actions"][0],
                low,
                high,
            )

            actual = np.asarray(
                action,
                dtype=np.float32,
            ).reshape(-1)

            self.assertEqual(
                actual.shape,
                learned.shape,
            )

            self.assertEqual(
                actual.shape,
                rbc.shape,
            )

            cooling_indices = [
                index
                for index, name in enumerate(
                    env.action_names[0]
                )
                if name == "cooling_device"
            ]

            self.assertEqual(
                cooling_indices,
                [2, 5, 8],
            )

            expected = learned.copy()

            for building_index, triggered in enumerate(
                audit["triggers"]
            ):
                if not triggered:
                    continue

                cooling_index = (
                    cooling_indices[
                        building_index
                    ]
                )

                expected[
                    cooling_index
                ] = rbc[
                    cooling_index
                ]

                audit[
                    "audited_interventions"
                ] += 1

            # Verify the actual applied action
            # matches the controller specification.
            np.testing.assert_allclose(
                actual,
                expected,
                atol=1e-6,
                rtol=0.0,
                err_msg=(
                    "Applied action differs from "
                    "the expected selective "
                    "cooling-only fallback."
                ),
            )

            # Explicitly check all action
            # dimensions unrelated to cooling.
            noncooling_indices = [
                index
                for index in range(
                    len(actual)
                )
                if index not in cooling_indices
            ]

            np.testing.assert_allclose(
                actual[noncooling_indices],
                learned[noncooling_indices],
                atol=1e-6,
                rtol=0.0,
                err_msg=(
                    "A noncooling IQL action "
                    "was modified."
                ),
            )

            # Verify action-space bounds.
            self.assertTrue(
                np.all(
                    actual >= low - 1e-6
                )
            )

            self.assertTrue(
                np.all(
                    actual <= high + 1e-6
                )
            )

            audit[
                "audited_steps"
            ] += 1

            # Clear captured data before
            # the next CityLearn timestep.
            audit[
                "learned_actions"
            ].clear()

            audit[
                "rbc_actions"
            ].clear()

            audit[
                "triggers"
            ].clear()

            return original_take_step(
                env,
                action,
            )

        audited_algo = AuditedAlgorithm(
            self.algo
        )

        with (
            patch.object(
                solar,
                "BasicRBC",
                AuditedRBC,
            ),
            patch.object(
                solar,
                "determine_trigger",
                audited_trigger,
            ),
            patch.object(
                solar,
                "take_step",
                audited_take_step,
            ),
        ):
            (
                metrics,
                _,
                _,
            ) = solar.evaluate_controller(
                algo=audited_algo,
                schema=solar.DEFAULT_SCHEMA,
                controller=controller,
                forecast_bias=-0.25,
                max_steps=719,
                time_mean=self.time_mean,
                safe_time_std=self.safe_time_std,
                active_mask=self.active_mask,
                ood_threshold=self.ood_threshold,
                risk_margin=0.50,
            )

        self.assertEqual(
            audit["audited_steps"],
            719,
        )

        self.assertEqual(
            audit["audited_interventions"],
            metrics["intervention_count"],
        )

        self.assertEqual(
            len(audit["learned_actions"]),
            0,
        )

        self.assertEqual(
            len(audit["rbc_actions"]),
            0,
        )

        self.assertEqual(
            len(audit["triggers"]),
            0,
        )

        return metrics

    def test_iql_actions_are_unchanged(self):
        metrics = self.audit_controller(
            "iql"
        )

        self.assertEqual(
            metrics["intervention_count"],
            0,
        )

    def test_guardrail_changes_only_triggered_cooling(self):
        metrics = self.audit_controller(
            "guarded"
        )

        self.assertGreater(
            metrics["intervention_count"],
            0,
        )

    def test_trust_aware_changes_only_triggered_cooling(self):
        metrics = self.audit_controller(
            "trust_aware_guarded"
        )

        self.assertGreater(
            metrics["intervention_count"],
            0,
        )

        self.assertGreater(
            metrics["low_trust_fraction"],
            0.99,
        )


if __name__ == "__main__":
    unittest.main()