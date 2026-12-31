#!/usr/bin/env python3
"""One-step, matched-history counterfactual diagnostic on frozen IQL trajectories.

Fits the old model recipes on the old randomized data only. Replays logged IQL
joint actions, changes one cooling component locally, and measures completed
post-action outcomes. Not a deployable controller or independent-weather test.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external/CityLearn'))
from collect_citylearn_action_outcomes import SCHEMA, flatten, take_step, cooling_indices


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def candidates(base, lo, hi, cap, offsets):
    # No candidate outside the experimental support ceiling. This does not
    # imply coverage of the joint state-action distribution or safety.
    upper = min(hi, cap)
    if not lo <= base <= upper + 1e-7:
        raise ValueError(f'Baseline action {base} outside supported range [{lo}, {upper}]')
    values = sorted({float(np.clip(base + x, lo, upper)) for x in offsets})
    return [v for v in values if abs(v - base) > 1e-6]


def features(name, obs, prev, action, ci):
    if name == 'M4':
        return np.concatenate((obs, action[..., ci]), axis=-1)
    return np.concatenate((obs, prev, action[..., ci]), axis=-1)


def fit_models(d):
    s = d['step']; ci = d['cooling_action_indices']
    train = (s >= 12) & (s < 120)
    if not train.any():
        raise ValueError('No original training rows')
    obs = d['observations']; prev = d['previous_completed_temperature_c']
    action = d['actions']; y = d['post_action_temperature_c']
    models = {}
    for name in ('M4', 'M6', 'RidgeResidual'):
        x = features(name, obs, prev, action, ci)
        if name == 'RidgeResidual':
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            target = y - prev
        else:
            model = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3,
                                        random_state=126, n_jobs=1)
            target = y
        model.fit(x[train], target[train]); models[name] = model
    return models, float(np.max(action[train][:, ci]))


def predict(models, ob, prev, action, ci):
    out = {}
    for name, model in models.items():
        value = model.predict(features(name, ob, prev, action, ci)[None, :])[0]
        out[name] = value + prev if name == 'RidgeResidual' else value
    out['Persistence'] = prev.copy()
    return out


def write_csv(path, rows):
    if not rows:
        raise ValueError('No output rows')
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    groups = sorted({(r['model'], r['building']) for r in rows})
    groups = [(m, 'all') for m in sorted({r['model'] for r in rows})] + groups
    result = []
    for m, b in groups:
        rr = [r for r in rows if r['model'] == m and (b == 'all' or r['building'] == b)]
        a = np.array([r['actual_delta_c'] for r in rr]); p = np.array([r['predicted_delta_c'] for r in rr]); e = p-a
        mask = abs(a) > .1
        absolute = np.array([r['predicted_temperature_c']-r['actual_temperature_c'] for r in rr])
        valid = [r for r in rr if r['occupied']]
        false_safe = sum(r['predicted_safe'] and not r['actual_safe'] for r in valid)
        predicted_safe = sum(r['predicted_safe'] for r in valid)
        result.append(dict(model=m, building=b, n=len(rr), meaningful_n=int(mask.sum()),
                           delta_mae_c=float(abs(e).mean()), zero_delta_mae_c=float(abs(a).mean()),
                           delta_p95_c=float(np.percentile(abs(e),95)),
                           direction_accuracy=float(np.mean(np.sign(p[mask])==np.sign(a[mask]))) if mask.any() else float('nan'),
                           absolute_mae_c=float(abs(absolute).mean()),
                           absolute_p95_c=float(np.percentile(abs(absolute),95)),
                           occupied_n=len(valid), predicted_safe_n=predicted_safe, false_safe_n=false_safe,
                           false_safe_given_predicted_safe=float(false_safe/predicted_safe) if predicted_safe else float('nan')))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-data', type=Path, default=ROOT/'data/citylearn_action_outcomes_v1_validation.npz')
    p.add_argument('--iql-data', type=Path, default=ROOT/'data/citylearn_iql_action_outcomes_v1.npz')
    p.add_argument('--schema', type=Path, default=SCHEMA)
    p.add_argument('--steps', type=int, nargs='+', default=[48, 144, 240, 480])
    p.add_argument('--offsets', type=float, nargs='+', default=[-.05,-.025,.025,.05])
    p.add_argument('--seed', type=int, default=126)
    p.add_argument('--out-prefix', type=Path, required=True)
    a = p.parse_args()
    if not all(np.isfinite(a.offsets)) or not any(v != 0 for v in a.offsets): p.error('Invalid offsets')
    paths = {k: Path(str(a.out_prefix)+suffix) for k,suffix in [('effects','_effects.csv'),('summary','_summary.csv'),('config','_config.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite outputs')
    train = load(a.train_data); d = load(a.iql_data)
    ci = d['cooling_action_indices']; acts = d['actions']; obs=d['observations']; prev=d['previous_completed_temperature_c']
    if not np.array_equal(ci, train['cooling_action_indices']) or not np.array_equal(d['indoor_observation_indices'],train['indoor_observation_indices']): raise ValueError('Training and IQL index mismatch')
    if not np.array_equal(d['step'], np.arange(len(acts))) or len(np.unique(d['episode_ids']))!=1: raise ValueError('Expected one contiguous IQL trajectory')
    if len(set(a.steps))!=len(a.steps) or any(t<13 or t>=len(acts) for t in a.steps): p.error('Steps must be distinct and after warmup')
    models, cap = fit_models(train)
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(str(a.schema.resolve()), central_agent=True)
    rows=[]
    def check(actual, expected, name):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-4,err_msg=name)
    def replay(t, candidate):
        ob=flatten(env.reset(seed=a.seed)); last=None
        for j in range(t+1):
            check(ob,obs[j],f'Observation mismatch at {j}')
            if j: check(last,prev[j],f'Previous temperature mismatch at {j}')
            action=candidate if j==t else acts[j]
            row,ob=take_step(env,ob,action,episode=0,step=j,last_completed_temperature=last)
            if row['simulator_time_step']!=d['simulator_time_step'][j]: raise ValueError('Simulator time mismatch')
            last=row['post_action_temperature_c']
            if j<t or np.array_equal(candidate,acts[t]):
                for key in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'):
                    check(row[key],d[key][j],f'{key} mismatch at {j}')
            if row['terminal'] and j<t: raise RuntimeError('Premature terminal')
        k=row['simulator_time_step']
        # Completed simulator comfort state: diagnostic labels only.
        def values(name): return np.array([getattr(b,name)[k] for b in env.buildings], dtype=float)
        row['setpoint']=values('indoor_dry_bulb_temperature_cooling_set_point')
        row['band']=values('comfort_band'); row['occupied']=values('occupant_count')>0
        row['cooling_electricity']=values('cooling_electricity_consumption')
        return row
    try:
        if not np.array_equal(cooling_indices(env),ci): raise ValueError('Simulator cooling index mismatch')
        lo,hi=env.action_space[0].low,env.action_space[0].high
        for t in a.steps:
            factual=acts[t].copy(); base=replay(t,factual); placebo=replay(t,factual)
            for key in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand','cooling_electricity','setpoint','band','occupied'):
                check(placebo[key],base[key],f'Placebo {key} mismatch at {t}')
            bp=predict(models,obs[t],prev[t],factual,ci)
            print(f'Step {t}: matched replay and placebo passed',flush=True)
            for b,k in enumerate(ci):
                for dose in candidates(float(factual[k]),float(lo[k]),float(hi[k]),cap,a.offsets):
                    action=factual.copy(); action[k]=dose
                    if np.array_equal(action,factual): continue
                    if np.count_nonzero(action!=factual)!=1: raise AssertionError('Non-target action changed')
                    actual=replay(t,action); preds=predict(models,obs[t],prev[t],action,ci)
                    temp=float(actual['post_action_temperature_c'][b]); st=float(actual['setpoint'][b]); band=float(actual['band'][b]); occ=bool(actual['occupied'][b])
                    for name, pred in preds.items():
                        pt=float(pred[b]); rows.append(dict(step=t,building=b+1,model=name,baseline_action=float(factual[k]),candidate_action=float(action[k]),
                            baseline_temperature_c=float(base['post_action_temperature_c'][b]),actual_temperature_c=temp,predicted_temperature_c=pt,
                            actual_delta_c=temp-float(base['post_action_temperature_c'][b]),predicted_delta_c=pt-float(bp[name][b]),
                            cooling_electricity_delta=float(actual['cooling_electricity'][b]-base['cooling_electricity'][b]),
                            district_net_electricity_delta=float(np.sum(actual['post_action_net_electricity']-base['post_action_net_electricity'])),
                            occupied=occ,lower_c=st-band,upper_c=st+band,actual_safe=bool(st-band<=temp<=st+band),predicted_safe=bool(st-band<=pt<=st+band)))
    finally: env.close()
    summary=summarize(rows)
    a.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    write_csv(paths['effects'],rows); write_csv(paths['summary'],summary)
    with paths['config'].open('x') as f: json.dump(dict(steps=a.steps, offsets=a.offsets,seed=a.seed,train_data=str(a.train_data), iql_data=str(a.iql_data), schema=str(a.schema), train_cooling_max=cap, models=list(models)+['Persistence'], target='completed temperature at action time', independence='same weather and one IQL trajectory; exploratory diagnostic', comfort_labels='completed simulator state; not used to predict temperature'),f,indent=2)
    for r in summary:
        if r['building']=='all': print(r)
    print('Saved:', paths)

if __name__=='__main__': main()
