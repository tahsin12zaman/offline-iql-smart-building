"""Unit checks for current-step post-action thermal labels (no CityLearn install needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_citylearn_action_outcomes import (
    flatten, take_step, make_actions, validate_doses, cooling_indices, summary,
)


class MockBuilding:
    def __init__(self):
        self.time_step = 0
        self.indoor_dry_bulb_temperature = np.full(50, 25.0)
        self.cooling_demand = np.zeros(50)
        self.net_electricity_consumption = np.zeros(50)


class MockEnv:
    def __init__(self):
        self.buildings = [MockBuilding()]
        self.action_names = [['cooling_device']]

    def step(self, actions):
        action = float(actions[0][0])
        b = self.buildings[0]
        ix = b.time_step
        b.indoor_dry_bulb_temperature[ix] -= 5 * action
        b.cooling_demand[ix] = 3 * action
        b.net_electricity_consumption[ix] = 2 * action
        b.time_step += 1
        return [np.array([25.], dtype=np.float32)], -action, False, False, {}


class MockBox:
    low = np.array([0., -1., 0.], dtype='float32')
    high = np.array([1., 1., 1.], dtype='float32')


def test_completed_temperature_differs_from_next_observation():
    env = MockEnv()
    r, next_obs = take_step(env, np.array([25.], dtype='float32'),
                            np.array([.1], dtype='float32'), episode=0, step=0)
    assert np.isclose(r['post_action_temperature_c'][0], 24.5)
    assert np.isclose(r['pre_action_nominal_temperature_c'][0], 25.)
    assert np.isclose(next_obs[0], 25.)
    assert np.isnan(r['previous_completed_temperature_c'][0])
    assert np.isclose(r['post_action_net_electricity'][0], .2)
    assert np.isclose(r['post_action_cooling_demand'][0], .3)


def test_alignment_prev_completed_feature_tracks_real_previous_temp():
    env = MockEnv()
    obs = np.array([25.], dtype='float32')
    first, obs = take_step(env, obs, np.array([.2], dtype='float32'), episode=0, step=0)
    second, obs = take_step(env, obs, np.array([0.], dtype='float32'), episode=0, step=1,
                            last_completed_temperature=first['post_action_temperature_c'])
    assert np.isclose(second['previous_completed_temperature_c'][0], 24.)
    assert np.isclose(second['post_action_temperature_c'][0], 25.)
    assert np.isclose(second['next_pre_action_observation'][0], 25.)


def test_real_observation_is_not_overwritten_with_post_action_label():
    env = MockEnv()
    original = np.array([25.], dtype='float32')
    r, next_obs = take_step(env, original, np.array([.5], dtype='float32'), episode=0, step=0)
    assert np.isclose(original[0], 25.)
    assert np.isclose(next_obs[0], 25.)
    assert np.isclose(r['post_action_temperature_c'][0], 22.5)


def test_action_sampler_enforces_bounds_and_warmup():
    rng = np.random.default_rng(2)
    doses = [0.0, 0.1, 0.2]
    base = make_actions(rng, MockBox, [0, 2], doses, 4, 12)
    assert np.allclose(base, 0.)
    for _ in range(50):
        v = make_actions(rng, MockBox, [0, 2], doses, 15, 12)
        assert v[1] == 0
        assert np.any(np.isclose(v[0], doses, rtol=0, atol=1e-7))
        assert np.any(np.isclose(v[2], doses, rtol=0, atol=1e-7))


def test_invalid_doses_rejected():
    with pytest.raises(ValueError):
        validate_doses([.1, .2], MockBox.low, MockBox.high, [0, 2])
    with pytest.raises(ValueError):
        validate_doses([0., 2.], MockBox.low, MockBox.high, [0])


def test_cooling_indices_detect_schema_mismatch():
    env = MockEnv()
    assert cooling_indices(env) == [0]
    env.action_names = [['electrical_storage']]
    with pytest.raises(ValueError):
        cooling_indices(env)


def test_flatten_gym_reset_tuple():
    assert flatten(([np.array([1, 2], dtype=float)], {})).tolist() == [1., 2.]


def test_summary_distinguishes_post_action_from_next_pre_action():
    data = dict(
        episode_ids=np.repeat([0, 1], 2),
        actions=np.array([[0.], [0.], [.1], [.2]]),
        post_action_temperature_c=np.array([[25.], [25.], [24.5], [24.]]),
        next_pre_action_observations=np.array([[25.], [25.], [25.], [25.]]),
    )
    result = summary(data, [0], [0])
    assert result['between_episode_mean_post_action_temp_std_c'] > 0.
    assert result['between_episode_mean_next_pre_action_obs_temp_std_c'] == 0.
