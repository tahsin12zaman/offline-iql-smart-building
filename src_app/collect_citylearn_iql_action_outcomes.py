#!/usr/bin/env python3
"""Collect factual IQL outcomes and audit cooling support; no policy retraining."""
import argparse
import json
from pathlib import Path
import numpy as np
from collect_citylearn_action_outcomes import SCHEMA, flatten, cooling_indices, take_step
from evaluate_citylearn_models import load_dataset, build_and_load_algo
from citylearn.citylearn import CityLearnEnv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema', type=Path, default=SCHEMA)
    p.add_argument('--data', type=Path, default=Path('data/citylearn_logged_multi.npz'))
    p.add_argument('--model', type=Path)
    p.add_argument('--max-steps', type=int, default=719)
    p.add_argument('--seed', type=int, default=126)
    p.add_argument('--out', type=Path, default=Path('data/citylearn_iql_action_outcomes_v1.npz'))
    a = p.parse_args()
    report_path = a.out.with_suffix('.json')
    if a.out.exists() or report_path.exists():
        p.error('Refusing to overwrite output or report')
    if a.max_steps < 14:
        p.error('Require at least 14 steps')
    if a.model is None:
        candidates = [Path('results/trust_ensemble/citylearn_iql_seed_0.d3'), Path('results/citylearn_iql_seed_0.d3')]
        a.model = next((x for x in candidates if x.is_file()), None)
    if a.model is None or not a.model.is_file():
        p.error('IQL checkpoint not found; specify --model PATH to existing .d3 file')
    dataset, observations, actions = load_dataset(str(a.data))
    algo = build_and_load_algo('iql', str(a.model), dataset, observations, actions)
    env = CityLearnEnv(str(a.schema.resolve()), central_agent=True)
    records = []
    try:
        ci = cooling_indices(env)
        ti = [i for i, name in enumerate(env.observation_names[0]) if name == 'indoor_dry_bulb_temperature']
        if len(ti) != len(ci):
            raise ValueError('Temperature index mismatch')
        low = np.asarray(env.action_space[0].low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.action_space[0].high, dtype=np.float32).reshape(-1)
        obs = flatten(env.reset(seed=a.seed))
        prev = None
        for step in range(min(a.max_steps, env.time_steps)):
            raw = np.asarray(algo.predict(obs.reshape(1,-1))[0], dtype=np.float32).reshape(-1)
            if raw.shape != low.shape or not np.isfinite(raw).all():
                raise ValueError('Invalid policy output')
            action = np.clip(raw, low, high)
            row, obs = take_step(env, obs, action, episode=0, step=step, last_completed_temperature=prev)
            records.append(row)
            prev = row['post_action_temperature_c']
            if row['terminal']:
                break
    finally:
        env.close()
    if len(records) < 14:
        raise RuntimeError('Insufficient completed transitions')
    mapping = {'observations':'pre_observation','actions':'action','next_pre_action_observations':'next_pre_action_observation','episode_ids':'episode_id','step':'step','simulator_time_step':'simulator_time_step','rewards':'reward','terminals':'terminal'}
    for key in ('pre_action_nominal_temperature_c','previous_completed_temperature_c','post_action_temperature_c','post_action_cooling_demand','post_action_net_electricity'):
        mapping[key] = key
    d = {key: np.stack([r[value] for r in records]) for key,value in mapping.items()}
    d.update(cooling_action_indices=np.array(ci), indoor_observation_indices=np.array(ti))
    # Exclude the first 13 steps to avoid the LSTM's demand-control warmup boundary.
    report = {'model':str(a.model), 'schema':str(a.schema), 'seed':a.seed, 'transitions':len(records), 'audit_steps':len(records)-13, 'buildings':[]}
    for b, idx in enumerate(ci):
        cool = d['actions'][13:,idx]
        temp = d['post_action_temperature_c'][13:,b]
        change = temp-d['previous_completed_temperature_c'][13:,b]
        report['buildings'].append({'building':b+1,'cooling_quantiles_0_50_95_99_100':np.quantile(cool,[0,.5,.95,.99,1]).tolist(),'fraction_above_training_max_0.3':float(np.mean(cool>0.3+1e-7)), 'temperature_min_max_c':[float(temp.min()),float(temp.max())], 'temperature_change_min_max_c':[float(change.min()),float(change.max())], 'fraction_change_abs_over_5c':float(np.mean(np.abs(change)>5)), 'net_electricity_sum':float(d['post_action_net_electricity'][13:,b].sum())})
    other = np.delete(d['actions'][13:], ci, axis=1)
    report['noncooling_action_nonzero_fraction'] = float(np.mean(np.abs(other)>1e-6)) if other.size else 0.0
    report['caveat'] = 'One factual IQL trajectory; not counterfactual or independent-weather validation. No policy modification.'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('xb') as f:
        np.savez_compressed(f, **d)
    with report_path.open('x') as f:
        json.dump(report,f,indent=2)
    print('IQL OPERATING-CONDITION AUDIT')
    print(json.dumps(report,indent=2))
    print('Saved:', a.out)

if __name__ == '__main__':
    main()
