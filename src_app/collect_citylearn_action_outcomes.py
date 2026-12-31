#!/usr/bin/env python3
"""Collect correctly aligned *post-action* CityLearn thermal outcomes.

This is a dedicated action-outcome dataset, NOT a replacement for the existing
IQL MDP transitions. In the vendored CityLearn environment, env.step() applies
an action to the current timestep and returns the next timestep's *pre-action*
observation. Consequently, next_obs indoor temperature may not contain the
just-completed action's temperature response. This collector explicitly reads
completed (post-action) simulator state at the time of the action.

It samples different actions on the SAME weather track across episodes. This is
valid for same-weather action-response analysis, NOT independent-weather testing.
Do not train/evaluate on different random episodes as if they were independent
weather scenarios. The dataset is for diagnostics and dynamics-model development.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / 'external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json'
OUT = ROOT / 'data/citylearn_action_outcomes_v1.npz'


def flatten(observation):
    if isinstance(observation, tuple):
        observation = observation[0]
    if isinstance(observation, list):
        observation = observation[0]
    return np.asarray(observation, dtype=np.float32).reshape(-1).copy()


def read_completed(buildings, name, index):
    vals = np.array([getattr(b, name)[index] for b in buildings], dtype=np.float32)
    if not np.isfinite(vals).all():
        raise ValueError(f'Nonfinite completed {name} at timestep {index}')
    return vals


def read_pre_action_temperature(buildings, index):
    return np.array([b.indoor_dry_bulb_temperature[index] for b in buildings], dtype=np.float32)


def cooling_indices(env):
    names = env.action_names[0]
    result = [i for i, name in enumerate(names) if name == 'cooling_device']
    if len(result) != len(env.buildings):
        raise ValueError(f'Expected {len(env.buildings)} cooling_device indices, got {result}; action_names={names}')
    return result


def take_step(env, observation, action, *, episode, step, last_completed_temperature=None):
    """Extract one true action outcome before the environment advances again."""
    indices = [int(b.time_step) for b in env.buildings]
    if len(set(indices)) != 1:
        raise ValueError(f'Inconsistent building timestep indices {indices}')
    t = indices[0]
    pre_temp = read_pre_action_temperature(env.buildings, t)
    result = env.step([action])
    if len(result) == 5:
        next_obs, reward, terminated, truncated, _ = result
        done = bool(terminated or truncated)
    else:
        next_obs, reward, done, _ = result
        done = bool(done)
    post_temp = read_completed(env.buildings, 'indoor_dry_bulb_temperature', t)
    post_cooling = read_completed(env.buildings, 'cooling_demand', t)
    post_energy = read_completed(env.buildings, 'net_electricity_consumption', t)
    if isinstance(reward, list):
        reward = np.asarray(reward, dtype=float).sum()
    reward = float(np.asarray(reward).sum())
    if not np.isfinite(reward):
        raise ValueError(f'Nonfinite reward at timestep {t}')
    next_flat = flatten(next_obs)
    if observation.shape != next_flat.shape:
        raise ValueError('Observation shape changed within an episode')
    if last_completed_temperature is None:
        last_completed_temperature = np.full(len(env.buildings), np.nan, dtype=np.float32)
    return dict(
        episode_id=int(episode), step=int(step), simulator_time_step=int(t),
        pre_observation=observation.copy(), action=action.copy(),
        pre_action_nominal_temperature_c=pre_temp,
        previous_completed_temperature_c=last_completed_temperature.copy(),
        post_action_temperature_c=post_temp,
        post_action_cooling_demand=post_cooling,
        post_action_net_electricity=post_energy,
        next_pre_action_observation=next_flat,
        reward=reward, terminal=done,
    ), next_flat


def make_actions(rng, action_space, inds, doses, step, warmup):
    low = np.asarray(action_space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(action_space.high, dtype=np.float32).reshape(-1)
    action = np.clip(np.zeros_like(low), low, high)
    if step >= warmup:
        for i in inds:
            action[i] = rng.choice(doses)
    if np.any(action < low-1e-6) or np.any(action > high+1e-6):
        raise ValueError('Action is outside CityLearn action space')
    return action


def validate_doses(doses, low, high, indices):
    if len(doses) < 2 or 0.0 not in doses or len(set(doses)) != len(doses):
        raise ValueError('Use at least two distinct cooling doses, including 0')
    for i in indices:
        if any(not np.isfinite(x) or x < max(0.0, float(low[i])) or x > float(high[i]) for x in doses):
            raise ValueError(f'Cooling doses out of bounds for action index {i}')


def summary(data, cooling_idx, indoor_idx):
    episode_ids = data['episode_ids']
    episode_list = np.unique(episode_ids)
    lengths = [int(np.sum(episode_ids == e)) for e in episode_list]
    out = dict(episodes=len(episode_list), transitions=len(episode_ids),
               episode_lengths=lengths, cooling_action_doses=np.unique(data['actions'][:, cooling_idx]).tolist(),
               target_description='post-action temperature at the current simulator time, NOT returned next observation',
               caveat='These episodes share the same weather; they are not independent weather shifts')
    if len(set(lengths)) == 1 and len(lengths) > 1:
        sampled = np.stack([data['post_action_temperature_c'][episode_ids == e] for e in episode_list])
        next_pre = np.stack([data['next_pre_action_observations'][episode_ids == e][:, indoor_idx] for e in episode_list])
        a = np.stack([data['actions'][episode_ids == e][:, cooling_idx] for e in episode_list])
        out.update(
            between_episode_mean_post_action_temp_std_c=float(np.std(sampled, axis=0).mean()),
            between_episode_max_post_action_temp_std_c=float(np.std(sampled, axis=0).max()),
            between_episode_mean_next_pre_action_obs_temp_std_c=float(np.std(next_pre, axis=0).mean()),
            between_episode_max_next_pre_action_obs_temp_std_c=float(np.std(next_pre, axis=0).max()),
            between_episode_mean_cooling_action_std=float(np.std(a, axis=0).mean()),
        )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--schema', type=Path, default=SCHEMA)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--episodes', type=int, default=6)
    p.add_argument('--max-steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=126)
    p.add_argument('--warmup', type=int, default=12)
    p.add_argument('--doses', type=float, nargs='+', default=[0, 0.05, 0.1, 0.2, 0.3])
    a = p.parse_args(argv)
    if a.episodes < 2 or a.max_steps < a.warmup + 2 or a.warmup < 0:
        p.error('Require >=2 episodes and >=2 steps after warmup')
    if a.out.exists():
        p.error(f'Refusing to overwrite existing file: {a.out}')
    if not a.schema.is_file():
        p.error(f'Schema not found: {a.schema}')
    # Load vendored CityLearn explicitly; no silent package mismatch.
    vendor = ROOT / 'external/CityLearn'
    sys.path.insert(0, str(vendor))
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(str(a.schema.resolve()), central_agent=True)
    try:
        inds = cooling_indices(env)
        low = np.asarray(env.action_space[0].low).reshape(-1)
        high = np.asarray(env.action_space[0].high).reshape(-1)
        validate_doses(a.doses, low, high, inds)
        indoor_idx = [i for i, n in enumerate(env.observation_names[0])
                      if n == 'indoor_dry_bulb_temperature']
        if len(indoor_idx) != len(env.buildings):
            raise ValueError('Could not identify one indoor-temperature observation per building')
        if a.max_steps > env.time_steps:
            p.error(f'--max-steps {a.max_steps} exceeds scenario length {env.time_steps}')
        rng = np.random.default_rng(a.seed)
        records = []
        for ep in range(a.episodes):
            obs = flatten(env.reset(seed=a.seed))
            last_temp = None
            for t in range(a.max_steps):
                action = make_actions(rng, env.action_space[0], inds, a.doses, t, a.warmup)
                r, obs = take_step(env, obs, action, episode=ep, step=t,
                                   last_completed_temperature=last_temp)
                records.append(r)
                last_temp = r['post_action_temperature_c']
                if r['terminal']:
                    break
            print(f'Episode {ep+1}/{a.episodes}: {t+1} completed actions', flush=True)
        data = {name: np.stack([r[name] for r in records])
                for name in ('pre_observation', 'action', 'pre_action_nominal_temperature_c',
                             'previous_completed_temperature_c', 'post_action_temperature_c',
                             'post_action_cooling_demand', 'post_action_net_electricity',
                             'next_pre_action_observation')}
        data.update(
            observations=data.pop('pre_observation'),
            actions=data.pop('action'),
            next_pre_action_observations=data.pop('next_pre_action_observation'),
            episode_ids=np.array([r['episode_id'] for r in records], dtype=np.int32),
            step=np.array([r['step'] for r in records], dtype=np.int32),
            simulator_time_step=np.array([r['simulator_time_step'] for r in records], dtype=np.int32),
            rewards=np.array([r['reward'] for r in records], dtype=np.float32),
            terminals=np.array([r['terminal'] for r in records], dtype=bool),
            cooling_action_indices=np.array(inds),
            indoor_observation_indices=np.array(indoor_idx),
        )
        report = summary(data, inds, indoor_idx)
        report['schema'] = str(a.schema)
        report['out'] = str(a.out)
        report['important'] = ('The returned next observation is NOT replaced. '
                               'Do NOT feed these outputs to the original IQL trainer as MDP transitions; '
                               'use the post_action_temperature_c column as a supervised action-outcome label.')
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, **data)
        a.out.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
        print('\nACTION-OUTCOME DATA ALIGNMENT REPORT')
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
