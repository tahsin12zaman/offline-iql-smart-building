#!/usr/bin/env python3
"""Blocked same-weather IQL-local action-response diagnostic; not a controller.

Requires the previously executed evaluate_citylearn_iql_counterfactual_transfer.py
and existing logged IQL and randomized datasets. No IQL training or modification.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evaluate_citylearn_iql_counterfactual_transfer import (
    ROOT, SCHEMA, load, candidates, flatten, take_step, cooling_indices, features,
)

# Chronological blocks; gaps exceed the simulator's 12-step lookback.
FIT = (13, 300)
CAL = (324, 456)
TEST = (504, 719)
DEFAULT_STEPS = dict(train=[24, 57, 89, 121, 166, 205, 247, 285],
                     calibration=[332, 358, 389, 418, 447],
                     test=[509, 535, 563, 590, 617, 645, 674, 701])


def validate_steps(steps, n):
    for name, (lo, hi) in zip(('train', 'calibration', 'test'), (FIT, CAL, TEST)):
        vals = steps[name]
        if len(vals) < 2 or len(set(vals)) != len(vals) or any(not lo <= t < min(hi, n) for t in vals):
            raise ValueError(f'{name}: use distinct steps in [{lo}, {min(hi,n)})')
    if set(steps['test']) & {48,144,240,480}:
        raise ValueError('Previously inspected counterfactual steps cannot be test cases')


def factual_features(d, t, b):
    # Only decision-time quantities. t-1, t-2 are completed measurements.
    prev = d['previous_completed_temperature_c']
    act = d['actions']; ci = d['cooling_action_indices']
    return np.array([prev[t,b], prev[t,b]-prev[t-1,b],
                     act[t,ci[b]], act[t-1,ci[b]],
                     d['pre_action_nominal_temperature_c'][t,b]], dtype=float)


def fit_factual(d):
    models=[]
    for b in range(len(d['cooling_action_indices'])):
        ts=range(*FIT)
        x=np.stack([factual_features(d,t,b) for t in ts]); y=d['post_action_temperature_c'][FIT[0]:FIT[1],b]-d['previous_completed_temperature_c'][FIT[0]:FIT[1],b]
        if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Nonfinite factual fitting values')
        models.append(make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x,y))
    return models


def fit_old_ridge(d):
    ci=d['cooling_action_indices']; train=(d['step']>=12)&(d['step']<120)
    x=features('RidgeResidual',d['observations'],d['previous_completed_temperature_c'],d['actions'],ci)
    y=d['post_action_temperature_c']-d['previous_completed_temperature_c']
    return make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x[train],y[train]), float(np.max(d['actions'][train][:,ci]))


def fit_slopes(rows, nbuildings):
    # Through-origin paired effects, not a regression on factual temperature.
    slopes=[]
    for b in range(1,nbuildings+1):
        rr=[r for r in rows if r['split']=='train' and r['building']==b]
        x=np.array([r['action_delta'] for r in rr]); y=np.array([r['actual_delta_c'] for r in rr])
        if len({r['step'] for r in rr})<2 or x@x<=1e-12: raise ValueError(f'Insufficient paired action variation for building {b}')
        slopes.append(float((x@y)/(x@x)))
    return slopes


def predictions(rows, d, old, factual, slopes):
    ci=d['cooling_action_indices']; obs=d['observations']; prev=d['previous_completed_temperature_c']; acts=d['actions']
    result=[]
    for r in rows:
        if r['split']=='train': continue
        t=r['step']; b=r['building']-1; a=acts[t].copy(); a[ci[b]]=r['candidate_action']
        x=features('RidgeResidual',obs[t],prev[t],a,ci)[None,:]
        x0=features('RidgeResidual',obs[t],prev[t],acts[t],ci)[None,:]
        old0=float(old.predict(x0)[0,b]+prev[t,b]); old_delta=float(old.predict(x)[0,b]-old.predict(x0)[0,b])
        pers=float(prev[t,b]); fb=pers+float(factual[b].predict(factual_features(d,t,b)[None,:])[0]); local=slopes[b]*r['action_delta']
        options={'Persistence':(pers,0.), 'OriginalRidgeResidual':(old0,old_delta),
                 'PersistencePlusOldDelta':(pers,old_delta), 'IQLFactualRidge':(fb,0.),
                 'IQLFactualPlusOldDelta':(fb,old_delta), 'PersistencePlusLocalDelta':(pers,local),
                 'IQLFactualPlusLocalDelta':(fb,local)}
        for model,(baseline,delta) in options.items():
            pred=baseline+delta
            result.append(dict(r,model=model,predicted_baseline_c=baseline,predicted_delta_c=delta,
                               predicted_temperature_c=pred,abs_error_c=abs(pred-r['actual_temperature_c']),
                               delta_error_c=abs(delta-r['actual_delta_c'])))
    return result


def calibrate(rows):
    # Descriptive empirical envelopes, NOT distribution-free safety guarantees.
    out={}
    for r in rows:
        if r['split']=='calibration':
            k=(r['model'],r['building']); out[k]=max(out.get(k,0.),r['abs_error_c'])
    return out


def summarize(rows, margins):
    output=[]
    for m in sorted({r['model'] for r in rows}):
        for b in ['all']+sorted({r['building'] for r in rows}):
            rr=[r for r in rows if r['split']=='test' and r['model']==m and (b=='all' or r['building']==b)]
            if not rr: continue
            occupied=[r for r in rr if r['occupied']]; actual_safe=sum(r['actual_safe'] for r in occupied)
            groups={(r['step'],r['building']):r for r in rr}.values()
            def safety(use_margin):
                safe=[]
                for r in occupied:
                    p=r['predicted_temperature_c']; margin=margins[(m,r['building'])] if use_margin else 0.
                    if r['lower_c']+margin<=p<=r['upper_c']-margin: safe.append(r)
                fs=sum(not r['actual_safe'] for r in safe)
                return len(safe),fs,sum(r['actual_safe'] for r in safe),fs/len(safe) if safe else None
            n,fs,tp,rate=safety(False); nc,fsc,tpc,ratec=safety(True)
            output.append(dict(model=m,building=b,n=len(rr),decision_groups=len(groups),occupied_n=len(occupied),actual_safe_n=actual_safe,
                               baseline_mae_c=float(np.mean([abs(r['predicted_baseline_c']-r['baseline_temperature_c']) for r in groups])),
                               absolute_mae_c=float(np.mean([r['abs_error_c'] for r in rr])),delta_mae_c=float(np.mean([r['delta_error_c'] for r in rr])),
                               absolute_p95_c=float(np.percentile([r['abs_error_c'] for r in rr],95)),predicted_safe_n=n,false_safe_n=fs,false_safe_rate=rate,true_safe_n=tp,
                               margin_safe_n=nc,margin_false_safe_n=fsc,margin_false_safe_rate=ratec,margin_true_safe_n=tpc,
                               empirical_interval_coverage=float(np.mean([r['abs_error_c']<=margins[(m,r['building'])]+1e-12 for r in rr]))))
    return output


def collect(d, schema, seed, cap, steps, offsets):
    from citylearn.citylearn import CityLearnEnv
    env=CityLearnEnv(str(schema.resolve()),central_agent=True)
    ci=d['cooling_action_indices']; acts=d['actions']; obs=d['observations']; prev=d['previous_completed_temperature_c']; rows=[]
    def check(a,b,label): np.testing.assert_allclose(a,b,rtol=0,atol=1e-4,err_msg=label)
    def replay(t,candidate):
        ob=flatten(env.reset(seed=seed)); last=None
        for j in range(t+1):
            check(ob,obs[j],f'observation {j}')
            if j: check(last,prev[j],f'previous temperature {j}')
            row,ob=take_step(env,ob,candidate if j==t else acts[j],episode=0,step=j,last_completed_temperature=last)
            if row['simulator_time_step']!=d['simulator_time_step'][j]: raise ValueError('Simulator time mismatch')
            last=row['post_action_temperature_c']
            if j<t or np.array_equal(candidate,acts[t]):
                for k in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'): check(row[k],d[k][j],f'{k} {j}')
            if row['terminal'] and j<t: raise ValueError('Early terminal')
        k=row['simulator_time_step']
        def val(name): return np.array([getattr(b,name)[k] for b in env.buildings],dtype=float)
        row.update(setpoint=val('indoor_dry_bulb_temperature_cooling_set_point'),band=val('comfort_band'),occupied=val('occupant_count')>0,cooling_electricity=val('cooling_electricity_consumption'))
        return row
    try:
        if not np.array_equal(cooling_indices(env),ci): raise ValueError('Cooling mapping mismatch')
        lo,hi=env.action_space[0].low,env.action_space[0].high
        for split,ts in steps.items():
            for t in ts:
                factual=acts[t].copy(); base=replay(t,factual); placebo=replay(t,factual)
                for k in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand','setpoint','band','occupied','cooling_electricity'): check(base[k],placebo[k],f'placebo {k} {t}')
                for b,k in enumerate(ci):
                    for dose in candidates(float(factual[k]),float(lo[k]),float(hi[k]),cap,offsets):
                        a=factual.copy(); a[k]=dose
                        if np.count_nonzero(a!=factual)!=1: raise ValueError('Expected exactly one changed cooling dimension')
                        r=replay(t,a); temp=float(r['post_action_temperature_c'][b]); base_temp=float(base['post_action_temperature_c'][b]); low=float(r['setpoint'][b]-r['band'][b]); high=float(r['setpoint'][b]+r['band'][b])
                        rows.append(dict(split=split,step=t,building=b+1,baseline_action=float(factual[k]),candidate_action=float(a[k]),action_delta=float(a[k]-factual[k]),baseline_temperature_c=base_temp,actual_temperature_c=temp,actual_delta_c=temp-base_temp,occupied=bool(r['occupied'][b]),lower_c=low,upper_c=high,actual_safe=bool(low<=temp<=high),district_net_electricity_delta=float(np.sum(r['post_action_net_electricity']-base['post_action_net_electricity'])),cooling_electricity_delta=float(r['cooling_electricity'][b]-base['cooling_electricity'][b])))
                print(f'{split} step {t}: replay/placebo passed, cumulative pairs={len(rows)}',flush=True)
    finally: env.close()
    return rows


def write_csv(path, rows):
    if not rows: raise ValueError('No rows')
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train-data',type=Path,default=ROOT/'data/citylearn_action_outcomes_v1_validation.npz'); p.add_argument('--iql-data',type=Path,default=ROOT/'data/citylearn_iql_action_outcomes_v1.npz'); p.add_argument('--schema',type=Path,default=SCHEMA); p.add_argument('--seed',type=int,default=126); p.add_argument('--offsets',type=float,nargs='+',default=[-.05,.05]); p.add_argument('--out-prefix',type=Path,required=True)
    for name,ts in DEFAULT_STEPS.items(): p.add_argument(f'--{name}-steps',type=int,nargs='+',default=ts)
    a=p.parse_args(); steps={s:getattr(a,s+'_steps') for s in DEFAULT_STEPS}; paths={k:Path(str(a.out_prefix)+'_'+k+ext) for k,ext in [('pairs','.csv'),('predictions','.csv'),('summary','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite outputs')
    if not all(np.isfinite(a.offsets)) or not min(a.offsets)<0<max(a.offsets): p.error('Offsets must include both signs and be finite')
    d=load(a.iql_data); rd=load(a.train_data); ci=d['cooling_action_indices']; n=len(d['actions'])
    validate_steps(steps,n)
    if n<FIT[1] or not np.array_equal(d['step'],np.arange(n)) or len(np.unique(d['episode_ids']))!=1: raise ValueError('Require one contiguous logged IQL trajectory')
    for k in ('cooling_action_indices','indoor_observation_indices'):
        if not np.array_equal(d[k],rd[k]): raise ValueError(f'Index mismatch: {k}')
    old,cap=fit_old_ridge(rd); factual=fit_factual(d)
    pairs=collect(d,a.schema,a.seed,cap,steps,a.offsets); slopes=fit_slopes(pairs,len(ci)); preds=predictions(pairs,d,old,factual,slopes); margins=calibrate(preds); summary=summarize(preds,margins)
    a.out_prefix.parent.mkdir(parents=True,exist_ok=True); write_csv(paths['pairs'],pairs); write_csv(paths['predictions'],preds); write_csv(paths['summary'],summary)
    config=dict(steps=steps,fit_block=FIT,calibration_block=CAL,test_block=TEST,offsets=a.offsets,seed=a.seed,local_slopes=slopes,calibration_max_abs_error_c={f'{m}:B{b}':v for (m,b),v in margins.items()},training_cap=cap,train_data=str(a.train_data),iql_data=str(a.iql_data),schema=str(a.schema),limitations='Single nominal weather, one frozen IQL trajectory; chronological diagnostic only. Comfort labels use completed simulator bounds. Margin is descriptive, not certified. No online training or controller evaluation.')
    with paths['config'].open('x') as f: json.dump(config,f,indent=2)
    print('Local slopes:',slopes)
    for r in summary:
        if r['building']=='all': print(r)
    print('Saved:',paths)

if __name__=='__main__': main()
