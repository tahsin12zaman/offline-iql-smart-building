#!/usr/bin/env python3
"""Check whether CityLearn cooling actions causally change thermal trajectories.

Research gate before attempting dynamics-aware safety-constrained IQL.
Uses matched counterfactual simulator rollouts, NOT a new learned controller.

For each building and pulse time, repeatedly reset the same scenario and apply
identical zero background actions, except one specified cooling-device action
at the pulse timestep in the treatment rollout. Thus pre-pulse history, all other
building actions, and all later actions are identical. Compare both factual
simulated trajectories and a same-action placebo repeat.

This tests simulator responsiveness only. It does not establish learnability
from the existing offline dataset, model generalization, or superiority of a
new algorithm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = ROOT / 'external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json'
DEFAULT_DATA = ROOT / 'data/citylearn_logged_multi.npz'
DEFAULT_OUT = ROOT / 'results/citylearn_cooling_action_effect_probe'


def extract_indices(names, num_buildings):
    indices = [i for i, name in enumerate(names) if name == 'cooling_device']
    if len(indices) != num_buildings:
        raise ValueError(f'Expected {num_buildings} cooling devices, got {indices}')
    return indices


def completed_value(building, name):
    """Read last completed state/energy after env.step, not future simulator data."""
    ix = int(building.time_step) - 1
    values = np.asarray(getattr(building, name), dtype=float)
    if ix < 0 or ix >= len(values):
        raise RuntimeError(f'No completed {name} at building index {ix}')
    value = float(values[ix])
    if not np.isfinite(value):
        raise RuntimeError(f'Non-finite {name} at completed index {ix}')
    return value


def read_offline_action_support(path, cooling_indices, indoor_indices):
    """Report independent action variance vs same-time indoor-temperature variance."""
    if not path.exists():
        return dict(available=False, warning=f'{path} is missing')
    with np.load(path, allow_pickle=False) as data:
        obs = data['observations']
        acts = data['actions']
        ids = data['episode_ids']
        episodes = np.unique(ids)
        lengths = [int(np.sum(ids == e)) for e in episodes]
        report = dict(available=True, episodes=int(len(episodes)), transitions=int(len(ids)),
                      episode_length=int(lengths[0]) if len(set(lengths)) == 1 else None)
        if len(set(lengths)) != 1 or len(episodes) < 2:
            report['warning'] = 'Unequal episode lengths or insufficient episodes; skipped time alignment'
            return report
        # Shape: [episode, same clock step, dimension].
        x = np.stack([obs[ids == e] for e in episodes], axis=0)
        a = np.stack([acts[ids == e] for e in episodes], axis=0)
        if a.shape[2] <= max(cooling_indices) or x.shape[2] <= max(indoor_indices):
            raise ValueError('Observed dataset dimensions do not match CityLearn schema')
        per_step_cooling_std = np.std(a[:, :, cooling_indices], axis=0)
        per_step_indoor_std = np.std(x[:, :, indoor_indices], axis=0)
        cooling_values = a[:, :, cooling_indices].reshape(-1)
        report.update(
            cooling_action_p01_p50_p99=[float(v) for v in np.quantile(cooling_values, [.01, .5, .99])],
            mean_between_episode_cooling_action_std=float(per_step_cooling_std.mean()),
            max_between_episode_cooling_action_std=float(per_step_cooling_std.max()),
            mean_between_episode_indoor_temp_std_c=float(per_step_indoor_std.mean()),
            max_between_episode_indoor_temp_std_c=float(per_step_indoor_std.max()),
            fraction_time_building_cells_varying_cooling_action=float((per_step_cooling_std > 1e-6).mean()),
            fraction_time_building_cells_varying_indoor_temp=float((per_step_indoor_std > 1e-6).mean()),
            warning='Repeated observation trajectories with distinct actions cannot establish an action->temperature model'
        )
        return report


def evaluate_single_trial(env, cooling_indices, low, high, *, building_index,
                          pulse_step, horizon, seed, use_high, pulse_action=None):
    """Return pre-pulse temperature and h post-action samples for one trial.

    Only the targeted cooling action is changed for one time step. The remaining
    action dimensions and subsequent actions are identical zero-background
    controls. A fresh seed-identical reset ensures the same external trajectory.
    """
    env.reset(seed=seed)
    base = np.clip(np.zeros_like(low, dtype=np.float32), low, high)
    ci = cooling_indices[building_index]
    high_value = float(high[ci]) if pulse_action is None else float(pulse_action)
    if not (np.isfinite(high_value) and high_value > float(base[ci]) + 1e-5
            and high_value <= float(high[ci]) + 1e-7):
        raise ValueError('Pulse action must be positive and within the cooling action space')
    pre = None
    points = []
    for t in range(pulse_step + horizon):
        action = base.copy()
        if t == pulse_step:
            pre = [completed_value(b, 'indoor_dry_bulb_temperature')
                   for b in env.buildings]
            if use_high:
                action[ci] = high_value
        result = env.step([action])
        if len(result) == 5:
            done = bool(result[2] or result[3])
        else:
            done = bool(result[2])
        if t >= pulse_step:
            for bi, b in enumerate(env.buildings):
                points.append(dict(after_steps=t-pulse_step+1, building_index=bi+1,
                                   indoor_c=completed_value(b, 'indoor_dry_bulb_temperature'),
                                   net_electricity=completed_value(b, 'net_electricity_consumption'),
                                   cooling_demand=completed_value(b, 'cooling_demand')))
        if done and t < pulse_step + horizon - 1:
            raise RuntimeError(f'Scenario terminated at step {t} before requested horizon ended')
    return np.asarray(pre, dtype=float), pd.DataFrame(points)


def paired_effect(base, treated, placebo, *, building_index, pulse_step, high_value,
                  pre_base, pre_treatment, pre_placebo, tolerance=1e-5):
    """Pair simulator samples; refuse attribution when placebo is unstable."""
    if max(np.max(np.abs(pre_treatment-pre_base)), np.max(np.abs(pre_placebo-pre_base))) > tolerance:
        raise RuntimeError('Pre-pulse temperatures differ despite identical actions')
    key = ['after_steps', 'building_index']
    check_cols = ['indoor_c', 'net_electricity', 'cooling_demand']
    if any(f.duplicated(key).any() for f in (base, treated, placebo)):
        raise ValueError('Duplicate trial horizon/building sample')
    b = base.set_index(key).sort_index()
    t = treated.set_index(key).sort_index()
    p = placebo.set_index(key).sort_index()
    if not b.index.equals(t.index) or not b.index.equals(p.index):
        raise ValueError('Unmatched trial sample indices')
    placebo_error = max(float(np.max(np.abs((p[c]-b[c]).to_numpy()))) for c in check_cols)
    if placebo_error > tolerance:
        raise RuntimeError(f'Same-action placebo differs by {placebo_error:.6g}: nondeterministic trial')
    out = t[check_cols].rename(columns=lambda c: c+'_treated').join(
        b[check_cols].rename(columns=lambda c: c+'_baseline'), how='inner').reset_index()
    for c in check_cols:
        out[f'delta_{c}'] = out[f'{c}_treated']-out[f'{c}_baseline']
    target = out.loc[out.building_index.eq(building_index)].copy()
    if target.empty:
        raise ValueError('Missing target building')
    d = target['delta_indoor_c'].to_numpy()
    cooling = target['delta_cooling_demand'].to_numpy()
    energy = target['delta_net_electricity'].to_numpy()
    summary = dict(building=building_index, pulse_step=pulse_step,
                   baseline_cooling_action=0., treated_cooling_action=float(high_value),
                   pre_pulse_temperature_c=float(pre_base[building_index-1]),
                   delta_temp_first_completed_c=float(d[0]),
                   delta_temp_last_completed_c=float(d[-1]),
                   peak_abs_temp_effect_c=float(np.max(np.abs(d))),
                   sum_net_electricity_effect=float(np.sum(energy)),
                   sum_cooling_demand_effect=float(np.sum(cooling)),
                   placebo_max_difference=float(placebo_error),
                   expected_cooling_direction_frac=float(np.mean(d < -tolerance)),
                   action_effect_detectable=bool(np.max(np.abs(d)) > tolerance))
    out['pulse_action'] = float(high_value)
    out['target_building'] = building_index
    out['pulse_step'] = pulse_step
    return summary, out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--schema', type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument('--offline-data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--pulse-steps', type=int, nargs='+', default=[48, 144])
    parser.add_argument('--buildings', type=int, nargs='+', default=[1])
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--pulse-actions', type=float, nargs='+', default=[0.1, 0.25, 0.5, 1.0],
                        help='Absolute cooling action applied for one step in the treatment; compared with zero.')
    parser.add_argument('--output-prefix', type=Path, default=DEFAULT_OUT)
    a = parser.parse_args(argv)
    if not a.pulse_steps or len(set(a.pulse_steps)) != len(a.pulse_steps) or min(a.pulse_steps) < 13:
        parser.error('Pulse times must be distinct and >= 13 (LSTM warmup is 12)')
    if a.horizon < 1 or not a.buildings or len(set(a.buildings)) != len(a.buildings):
        parser.error('Use positive horizon and unique target building numbers')
    if not a.pulse_actions or len(set(a.pulse_actions)) != len(a.pulse_actions) or any(
            not np.isfinite(x) for x in a.pulse_actions):
        parser.error('Provide distinct finite pulse actions')
    if a.seed < 0:
        parser.error('Seed must be nonnegative')
    if not a.schema.is_file():
        parser.error(f'CityLearn schema does not exist: {a.schema}')
    # Local vendored simulator only. Never import third-party CityLearn silently.
    vendor = ROOT / 'external/CityLearn'
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(str(a.schema), central_agent=True)
    try:
        n = len(env.buildings)
        if any(x < 1 or x > n for x in a.buildings):
            parser.error(f'Building indices must be in range 1..{n}')
        indices = extract_indices(env.action_names[0], n)
        low = np.asarray(env.action_space[0].low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.action_space[0].high, dtype=np.float32).reshape(-1)
        if max(indices) >= len(low):
            raise ValueError('Invalid action-name/space mapping')
        for b in a.buildings:
            ci = indices[b-1]
            background = max(0., float(low[ci]))
            if any(x <= background + 1e-5 or x > float(high[ci]) + 1e-7
                   for x in a.pulse_actions):
                parser.error(f'Pulse actions must be in ({background}, {float(high[ci])}] for building {b}')
        if not all('DynamicsBuilding' in type(b).__name__ for b in env.buildings):
            raise RuntimeError('Scenario buildings are not all dynamics-enabled')
        max_steps = env.time_steps
        if any(t + a.horizon > max_steps for t in a.pulse_steps):
            parser.error(f'Pulse time + horizon must be <= scenario time_steps={max_steps}')
        indoor_idx = [i for i, x in enumerate(env.observation_names[0])
                      if x == 'indoor_dry_bulb_temperature']
        if len(indoor_idx) != n:
            raise ValueError('Unexpected number of indoor temperature observation features')
        support = read_offline_action_support(a.offline_data, indices, indoor_idx)
        summaries, details = [], []
        for step in a.pulse_steps:
            for b in a.buildings:
                print(f'Action-response probe: building={b} pulse_step={step}, horizon={a.horizon}', flush=True)
                trial = dict(env=env, cooling_indices=indices, low=low, high=high,
                             building_index=b-1, pulse_step=step, horizon=a.horizon, seed=a.seed)
                pb, base = evaluate_single_trial(**trial, use_high=False)
                pp, placebo = evaluate_single_trial(**trial, use_high=False)
                for dose in a.pulse_actions:
                    print(f'  cooling action={dose:.3f}', flush=True)
                    pt, treat = evaluate_single_trial(**trial, use_high=True, pulse_action=dose)
                    summary, detail = paired_effect(base, treat, placebo, building_index=b,
                                                    pulse_step=step, high_value=float(dose),
                                                    pre_base=pb, pre_treatment=pt, pre_placebo=pp)
                    summaries.append(summary)
                    details.append(detail)
        a.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        summary_df = pd.DataFrame(summaries)
        summary_df.to_csv(str(a.output_prefix) + '_summary.csv', index=False)
        pd.concat(details, ignore_index=True).to_csv(str(a.output_prefix) + '_effects.csv', index=False)
        config = dict(schema=str(a.schema), offline_data=str(a.offline_data),
                      pulse_steps=a.pulse_steps, pulse_actions=a.pulse_actions, buildings=a.buildings, horizon=a.horizon,
                      seed=a.seed, simulator='vendored CityLearn LSTMDynamicsBuilding',
                      action_test='one-step cooling dose versus zero cooling from identical prehistory',
                      all_other_actions='zero and identical', background='zero',
                      placebo='repeat same-action episode to ensure deterministic attribution',
                      offline_support=support,
                      caveat='Feasibility only; not learned model or validated controller')
        Path(str(a.output_prefix) + '_config.json').write_text(json.dumps(config, indent=2))
        print('\nEXISTING OFFLINE DATA SUPPORT')
        print(json.dumps(support, indent=2))
        print('\nCOUNTERFACTUAL ACTION-RESPONSE SUMMARY')
        print(summary_df.to_string(index=False, float_format=lambda z: f'{z:.6f}'))
        print('\nInterpretation: temperature deltas = pulse-action minus zero-cooling.')
        print('A nonzero delta proves only simulator responsiveness, not predictive model quality.')
        print('No superiority claim is justified from this test alone.')
        print('Output prefix:', a.output_prefix)
    finally:
        env.close()


if __name__ == '__main__':
    main()
