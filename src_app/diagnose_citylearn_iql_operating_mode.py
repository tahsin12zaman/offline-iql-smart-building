#!/usr/bin/env python3
"""Replay frozen logged IQL actions once; audit decision-time HVAC metadata.
No policy training, action changes, future-state selection or new counterfactuals.
The extra simulator metadata is an explicit privileged diagnostic, not part of the
original 52-dimensional policy observation. All comparisons are development-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_citylearn_action_outcomes import ROOT, SCHEMA, flatten, take_step, cooling_indices


def read_decision(building, step):
    t = int(building.time_step)
    mode = float(building.energy_simulation.hvac_mode[t])
    if mode not in (0, 1, 2, 3):
        raise ValueError(f'Unexpected HVAC mode {mode} at {step}')
    active = building.observations(normalize=False, periodic_normalization=False)
    occupant = float(building.occupant_count[t])
    setpoint = float(building.indoor_dry_bulb_temperature_cooling_set_point[t])
    band = float(building.comfort_band[t])
    ready = bool(building.simulate_dynamics)
    enabled = bool('cooling_device' in building.active_actions or 'cooling_or_heating_device' in building.active_actions)
    for key, value in [('occupant_count', occupant), ('indoor_dry_bulb_temperature_cooling_set_point', setpoint)]:
        if key not in active:
            raise ValueError(f'{key} not in active observations')
        np.testing.assert_allclose(active[key], value, atol=1e-6, rtol=0)
    if not np.isfinite([occupant,setpoint,band]).all() or band<0:
        raise ValueError('Invalid decision metadata')
    return dict(step=step,simulator_time_step=t,hvac_mode=int(mode),dynamics_ready=ready,
                cooling_action_enabled=enabled,cooling_gate=bool(ready and enabled and mode in (1,3)),
                hvac_in_original_observations='hvac_mode' in active,band_in_original_observations='comfort_band' in active,
                current_occupant_count=occupant,current_occupied=bool(occupant>0),current_setpoint_c=setpoint,current_band_c=band,
                current_lower_c=setpoint-band,current_upper_c=setpoint+band,
                cooling_nominal_power=float(building.cooling_device.nominal_power))


def replay(args,d,cfg):
    from citylearn.citylearn import CityLearnEnv
    env=CityLearnEnv(str(args.schema.resolve()),central_agent=True)
    rows=[]
    try:
        ci=np.asarray(cooling_indices(env))
        np.testing.assert_array_equal(ci,d['cooling_action_indices'])
        ob=flatten(env.reset(seed=int(cfg['seed'])))
        prev=None
        for t,action in enumerate(d['actions']):
            np.testing.assert_allclose(ob,d['observations'][t],atol=1e-4,rtol=0,err_msg=f'observation {t}')
            if prev is not None:
                np.testing.assert_allclose(prev,d['previous_completed_temperature_c'][t],atol=1e-4,rtol=0)
            states=[read_decision(b,t) for b in env.buildings]
            row,ob=take_step(env,ob,action,episode=0,step=t,last_completed_temperature=prev)
            if int(row['simulator_time_step'])!=int(d['simulator_time_step'][t]): raise ValueError('Simulator time mismatch')
            for k in ('post_action_temperature_c','post_action_cooling_demand','post_action_net_electricity'):
                np.testing.assert_allclose(row[k],d[k][t],atol=1e-4,rtol=0,err_msg=f'{k} {t}')
            for i,(b,s) in enumerate(zip(env.buildings,states)):
                j=s['simulator_time_step']
                np.testing.assert_allclose([b.occupant_count[j],b.indoor_dry_bulb_temperature_cooling_set_point[j],b.comfort_band[j]],
                                           [s['current_occupant_count'],s['current_setpoint_c'],s['current_band_c']],atol=1e-6,rtol=0)
                rows.append(dict(s,building=i+1,baseline_action=float(action[ci[i]]),
                                 completed_temperature_c=float(row['post_action_temperature_c'][i]),
                                 completed_cooling_demand=float(row['post_action_cooling_demand'][i]),
                                 completed_cooling_electricity=float(b.cooling_electricity_consumption[j])))
            prev=row['post_action_temperature_c'].copy()
            if row['terminal'] and t+1<len(d['actions']): raise ValueError('Premature termination')
            if t%100==0: print(f'Replay {t}: alignment passed',flush=True)
    finally: env.close()
    return pd.DataFrame(rows)


def analyze(meta,pairs,preds,cfg):
    keys=['step','building']
    p=pairs.merge(meta,on=keys,validate='many_to_one',suffixes=('','_replay'),how='left',indicator=True)
    if not p['_merge'].eq('both').all(): raise ValueError('Missing decision metadata')
    p=p.drop(columns='_merge')
    for a,b in [('baseline_action','baseline_action_replay'),('baseline_temperature_c','completed_temperature_c'),('lower_c','current_lower_c'),('upper_c','current_upper_c')]:
        np.testing.assert_allclose(p[a],p[b],atol=1e-4,rtol=0,err_msg=f'counterfactual join {a}')
    if not p.occupied.eq(p.current_occupied).all(): raise ValueError('Occupancy mismatch')
    groups=[]
    for (t,b),g in p.groupby(keys):
        positive=g[g.action_delta>1e-6]; negative=g[g.action_delta< -1e-6]
        def peak(q,col): return float(q[col].abs().max()) if len(q) else None
        groups.append(dict(step=int(t),building=int(b),split=g.split.iloc[0],hvac_mode=int(g.hvac_mode.iloc[0]),
                           dynamics_ready=bool(g.dynamics_ready.iloc[0]),cooling_gate=bool(g.cooling_gate.iloc[0]),
                           baseline_action=float(g.baseline_action.iloc[0]),baseline_cooling_demand=float(g.completed_cooling_demand.iloc[0]),
                           baseline_cooling_electricity=float(g.completed_cooling_electricity.iloc[0]),
                           n_positive=len(positive),n_negative=len(negative),positive_max_abs_temp_effect=peak(positive,'actual_delta_c'),
                           negative_max_abs_temp_effect=peak(negative,'actual_delta_c'),positive_max_abs_energy_effect=peak(positive,'cooling_electricity_delta'),
                           negative_max_abs_energy_effect=peak(negative,'cooling_electricity_delta')))
    groups=pd.DataFrame(groups)
    slopes={}
    for b in sorted(p.building.unique()):
        g=p[(p.split=='train')&(p.building==b)&p.cooling_gate]
        x=g.action_delta.to_numpy(); y=g.actual_delta_c.to_numpy()
        if g.step.nunique()<2 or x@x<=1e-12: raise ValueError('Insufficient active training groups')
        slopes[int(b)]=float((x@y)/(x@x))
    q=preds[preds.model.eq('IQLFactualPlusLocalDelta')].copy()
    q=q.merge(meta[keys+['hvac_mode','cooling_gate']],on=keys,validate='many_to_one',how='left')
    if q.cooling_gate.isna().any(): raise ValueError('Missing prediction metadata')
    q['gated_delta_c']=q.action_delta*q.building.map(slopes)*q.cooling_gate.astype(float)
    q['gated_temperature_c']=q.predicted_baseline_c+q.gated_delta_c
    results=[]
    for split in ('calibration','test'):
        for b in ['all',*sorted(p.building.unique())]:
            g=q[q.split.eq(split)&(True if b=='all' else q.building.eq(b))]
            for model,dp,tp in [('original','predicted_delta_c','predicted_temperature_c'),('mode_gated','gated_delta_c','gated_temperature_c')]:
                e=g[tp]-g.actual_temperature_c; de=g[dp]-g.actual_delta_c
                results.append(dict(split=split,building=str(b),model=model,n=len(g),decision_groups=len(g[keys].drop_duplicates()),
                                    gate_off_n=int((~g.cooling_gate).sum()),absolute_mae_c=float(e.abs().mean()),delta_mae_c=float(de.abs().mean()),
                                    max_abs_error_c=float(e.abs().max()),p95_abs_error_c=float(e.abs().quantile(.95))))
    return groups,q,pd.DataFrame(results),slopes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema',type=Path,default=SCHEMA)
    p.add_argument('--iql-data',type=Path,default=ROOT/'data/citylearn_iql_action_outcomes_v1.npz')
    p.add_argument('--source-prefix',type=Path,default=ROOT/'results/citylearn_iql_local_response_v2')
    p.add_argument('--out-prefix',type=Path,required=True)
    a=p.parse_args()
    paths={k:Path(str(a.out_prefix)+'_'+k+ext) for k,ext in [('metadata','.csv'),('groups','.csv'),('predictions','.csv'),('summary','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite outputs')
    cfg=json.loads(Path(str(a.source_prefix)+'_config.json').read_text())
    if Path(cfg['schema']).resolve()!=a.schema.resolve() or Path(cfg['iql_data']).resolve()!=a.iql_data.resolve(): p.error('Replay must use same schema and data')
    with np.load(a.iql_data,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    if not np.array_equal(d['step'],np.arange(len(d['actions']))) or len(np.unique(d['episode_ids']))!=1: p.error('Expected one contiguous trajectory')
    pairs=pd.read_csv(str(a.source_prefix)+'_pairs.csv'); preds=pd.read_csv(str(a.source_prefix)+'_predictions.csv')
    meta=replay(a,d,cfg); groups,pred,summary,slopes=analyze(meta,pairs,preds,cfg)
    a.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    for k,v in [('metadata',meta),('groups',groups),('predictions',pred),('summary',summary)]: v.to_csv(paths[k],index=False,mode='x')
    with paths['config'].open('x') as f: json.dump(dict(source_prefix=str(a.source_prefix),schema=str(a.schema),active_training_slopes=slopes,limitations='Simulator metadata diagnostic, same nominal development trajectory; HVAC mode and comfort band not in original observations; no new action outcomes; gate is structural, no saturation model; no independent validation or safety claim.'),f,indent=2)
    print('HVAC metadata counts after warmup:')
    print(meta[meta.step>=13].groupby(['building','hvac_mode','cooling_gate']).size().to_string())
    print('Calibration step 389:'); print(groups[groups.step.eq(389)].to_string(index=False))
    print('Active-training slopes:',slopes); print(summary.to_string(index=False)); print('Saved:',paths)

if __name__=='__main__': main()
