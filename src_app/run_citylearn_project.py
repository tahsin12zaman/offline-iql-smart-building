#!/usr/bin/env python3
"""Unified CityLearn project runner; reuse frozen controllers, no retraining.

Two demonstrations: the existing normal-operation benchmark and an outage-inclusive
window. During an outage, affected buildings keep the original IQL action rather
than using a thermal model calibrated only on normal operation. This is a fallback,
not optimized outage control or a guarantee of comfort or energy savings.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODES = ('iql', 'fixed_step', 'dynamics_constant', 'dynamics_adaptive')
WINDOWS = {'benchmark': (504, 719), 'outage_demo': (324, 719)}


def decide(mode, proposed, previous, older, previous_action, obs, labels, outage,
           ci, ti, lo, hi, models, cfg, heuristic, selector, margin_for):
    """Select cooling actions only. Never call the normal predictor on outage rows."""
    action = proposed.copy()
    details = []
    for b, k in enumerate(ci):
        base = float(proposed[k])
        info = dict(reason='iql', predicted_temperature_c=np.nan,
                    predicted_baseline_temperature_c=np.nan, margin_lower_c=np.nan,
                    margin_upper_c=np.nan, predicted_safe=False)
        if mode == 'iql':
            pass
        elif outage[b]:
            info['reason'] = 'outage_iql_fallback'
        elif not labels['occupied'][b]:
            info['reason'] = 'unoccupied_iql'
        elif mode == 'fixed_step':
            action[k] = heuristic(base, float(previous[b]), float(labels['lower'][b]),
                                  float(labels['upper'][b]), float(lo[k]), float(hi[k]),
                                  float(cfg['training_cap']), .2, 1.5, None)
            info['reason'] = 'fixed_step'
        elif mode in ('dynamics_constant', 'dynamics_adaptive'):
            margin_mode = 'constant' if mode == 'dynamics_constant' else 'adaptive_asymmetric'
            x = np.array([[previous[b], previous[b]-older[b], base,
                           previous_action[k], obs[ti[b]]]], dtype=float)
            baseline = float(previous[b]) + float(models[b].predict(x)[0])
            slope = float(cfg['local_slopes'][b])
            envelope = cfg['envelopes']['factual_local'][str(b+1)]
            chosen, reason, _, _ = selector(base, baseline, slope,
                float(labels['lower'][b]), float(labels['upper'][b]), float(lo[k]),
                float(hi[k]), float(cfg['training_cap']), .2, .05, envelope, margin_mode, 1.)
            action[k] = chosen
            delta = float(action[k])-base
            ml, mu = margin_for(delta, envelope, margin_mode, 1.)
            temp = baseline+slope*delta
            info.update(reason=reason, predicted_temperature_c=temp,
                        predicted_baseline_temperature_c=baseline,
                        margin_lower_c=ml, margin_upper_c=mu,
                        predicted_safe=bool(labels['lower'][b]+ml<=temp<=labels['upper'][b]-mu))
        else:
            raise ValueError(f'Unknown controller {mode}')
        details.append(info)
    others = np.setdiff1d(np.arange(len(action)), ci)
    if not np.array_equal(action[others], proposed[others]):
        raise AssertionError('Noncooling action modified')
    if np.any(abs(action[ci]-proposed[ci])>.2+1e-6) or np.any(action<lo-1e-6) or np.any(action>hi+1e-6):
        raise AssertionError('Invalid action or intervention budget')
    if not np.array_equal(action[ci[outage]], proposed[ci[outage]]):
        raise AssertionError('Outage fallback modified IQL cooling action')
    return action, details


def run(mode, start, stop, schema, policy, d, cfg, models):
    from citylearn.citylearn import CityLearnEnv
    from collect_citylearn_action_outcomes import flatten, take_step, cooling_indices
    from evaluate_citylearn_iql_comfort_timing import current_labels, measure, violation, heuristic, select_adaptive, margin_for
    env = CityLearnEnv(str(schema.resolve()), central_agent=True)
    rows = []
    previous = older = previous_action = None
    try:
        ci = np.asarray(cooling_indices(env)); names = env.observation_names[0]
        ti = np.asarray([i for i,n in enumerate(names) if n=='indoor_dry_bulb_temperature'])
        oi = np.asarray([i for i,n in enumerate(names) if n=='power_outage'])
        np.testing.assert_array_equal(ci, d['cooling_action_indices'])
        np.testing.assert_array_equal(ti, d['indoor_observation_indices'])
        np.testing.assert_array_equal(oi, [28,39,50])
        if len(ci)!=3 or len(names)!=d['observations'].shape[1]:
            raise ValueError('Unexpected simulator schema')
        lo = np.asarray(env.action_space[0].low,dtype=np.float32)
        hi = np.asarray(env.action_space[0].high,dtype=np.float32)
        obs = flatten(env.reset(seed=cfg['seed']))
        for t in range(stop):
            raw = np.asarray(policy.predict(obs.reshape(1,-1))[0],dtype=np.float32).reshape(-1)
            if raw.shape!=lo.shape or not np.isfinite(raw).all(): raise ValueError('Invalid IQL output')
            proposed = np.clip(raw,lo,hi)
            if t<start or mode=='iql':
                np.testing.assert_allclose(obs,d['observations'][t],atol=1e-4,rtol=0,err_msg=f'Nominal replay obs {t}')
                np.testing.assert_allclose(proposed,d['actions'][t],atol=1e-5,rtol=0,err_msg=f'Nominal replay action {t}')
            if t<start:
                action=d['actions'][t].copy()
            else:
                labels=current_labels(env)
                signal=obs[oi]
                if not np.isin(signal,[0.,1.]).all(): raise ValueError('Invalid outage signal')
                outage=signal.astype(bool)
                action,details=decide(mode,proposed,previous,older,previous_action,obs,labels,outage,
                                     ci,ti,lo,hi,models,cfg,heuristic,select_adaptive,margin_for)
            row,nextobs=take_step(env,obs,action,episode=0,step=t,last_completed_temperature=previous)
            if t<start or mode=='iql':
                for key in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'):
                    np.testing.assert_allclose(row[key],d[key][t],atol=1e-4,rtol=0,err_msg=f'Replay {key} {t}')
            if t>=start:
                j=row['simulator_time_step']; m=measure(env,j)
                for key in ('occupied','lower','upper'):
                    np.testing.assert_allclose(labels[key],m[key],atol=1e-6,rtol=0,err_msg=f'Current label alignment {key} {t}')
                for b,k in enumerate(ci):
                    building=env.buildings[b]
                    np.testing.assert_equal(int(building.power_outage_signal[j]),int(outage[b]))
                    temp=float(m['temp'][b]); lower=float(m['lower'][b]); upper=float(m['upper'][b]); v=violation(temp,lower,upper)
                    demand=float(row['post_action_cooling_demand'][b])
                    supplied=float(building.energy_from_cooling_device[j]+building.energy_from_cooling_storage[j])
                    # Requested demand and delivered thermal energy are distinct from electrical energy.
                    solar=float(abs(building.solar_generation[j])); soc=float(building.electrical_storage.soc[j])
                    if not np.isfinite([demand,supplied,solar,soc]).all(): raise ValueError('Nonfinite resource metric')
                    r=dict(controller=mode,step=t,building=b+1,occupied=bool(m['occupied'][b]),outage=bool(outage[b]),
                        temperature_c=temp,lower_c=lower,upper_c=upper,violation_c=v,
                        baseline_cooling=float(proposed[k]),applied_cooling=float(action[k]),
                        action_delta=float(action[k]-proposed[k]),cooling_changed=bool(abs(action[k]-proposed[k])>1e-6),
                        noncooling_changed=False,net_kwh=float(m['net'][b]),cooling_kwh=float(m['cooling'][b]),
                        cost=float(m['cost'][b]),carbon=float(m['carbon'][b]),solar_generation_kwh=solar,
                        battery_soc_raw=soc,requested_cooling_thermal_kwh=demand,delivered_cooling_thermal_kwh=supplied,
                        cooling_delivery_gap_thermal_kwh=max(0.,demand-supplied),**details[b])
                    r['false_safe']=bool(r['predicted_safe'] and r['occupied'] and v>0)
                    rows.append(r)
            older,previous,previous_action=previous,row['post_action_temperature_c'].copy(),action.copy()
            obs=nextobs
            if row['terminal'] and t+1<stop: raise ValueError('Premature termination')
        if len(rows)!=3*(stop-start): raise AssertionError('Incomplete rollout')
        return rows
    finally:
        env.close()


def report(rows, mode, start, stop):
    from evaluate_citylearn_iql_recovery_closedloop import summarize
    s=summarize(rows,mode,start,stop)
    for key, subset in [('normal',[r for r in rows if not r['outage']]),('outage',[r for r in rows if r['outage']])]:
        occ=[r for r in subset if r['occupied']]
        s.update({f'{key}_building_steps':len(subset),f'{key}_occupied_steps':len(occ),
                  f'{key}_occupied_discomfort_pct':100*float(np.mean([r['violation_c']>0 for r in occ])) if occ else None,
                  f'{key}_occupied_mean_violation_c':float(np.mean([r['violation_c'] for r in occ])) if occ else None,
                  f'{key}_cooling_delivery_gap_thermal_kwh':sum(r['cooling_delivery_gap_thermal_kwh'] for r in subset)})
    s['outage_fallback_n']=sum(r['reason']=='outage_iql_fallback' for r in rows)
    s['predicted_safe_n']=sum(r['predicted_safe'] for r in rows)
    s['false_safe_n']=sum(r['false_safe'] for r in rows)
    return s


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--window',choices=['both',*WINDOWS],default='both')
    p.add_argument('--out-prefix',type=Path,required=True)
    a=p.parse_args()
    windows=list(WINDOWS) if a.window=='both' else [a.window]
    paths={k:Path(str(a.out_prefix)+'_'+k+ext) for k,ext in [('trace','.csv'),('summary','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite outputs')
    from collect_citylearn_action_outcomes import SCHEMA
    from evaluate_citylearn_iql_counterfactual_transfer import load
    from evaluate_citylearn_iql_local_response import fit_factual,FIT
    from evaluate_citylearn_iql_comfort_timing import fit_envelopes
    from evaluate_citylearn_models import load_dataset,build_and_load_algo
    schema=SCHEMA
    d=load(ROOT/'data/citylearn_iql_action_outcomes_v1.npz')
    cfg=json.loads((ROOT/'results/citylearn_iql_local_response_v2_config.json').read_text())
    if Path(cfg['schema']).resolve()!=schema.resolve() or tuple(cfg['fit_block'])!=FIT or tuple(cfg['test_block'])!=WINDOWS['benchmark']:
        raise ValueError('Unexpected calibration inputs')
    if len(d['actions'])<719 or not np.array_equal(d['step'],np.arange(len(d['actions']))): raise ValueError('Incomplete reference trajectory')
    signal=d['observations'][:,[28,39,50]]
    if not np.isin(signal,[0.,1.]).all(): raise ValueError('Invalid reference outage signal')
    cfg['outage_steps']=np.flatnonzero(signal.any(axis=1)).tolist()
    if sorted(set(cfg['outage_steps'])&set(cfg['steps']['calibration']))!=[389]: raise ValueError('Unexpected calibration outage')
    cfg['envelopes']=fit_envelopes(ROOT/'results/citylearn_iql_local_response_v2_predictions.csv',cfg)
    models=fit_factual(d)
    model_path=ROOT/'results/trust_ensemble/citylearn_iql_seed_0.d3'
    dataset,observations,actions=load_dataset(str(ROOT/'data/citylearn_logged_multi.npz'))
    policy=build_and_load_algo('iql',str(model_path),dataset,observations,actions)
    rows=[]; summaries=[]
    for window in windows:
        start,stop=WINDOWS[window]
        for mode in MODES:
            print(f'Running {window}: {mode}',flush=True)
            rr=run(mode,start,stop,schema,policy,d,cfg,models)
            s=report(rr,mode,start,stop)
            if window=='benchmark':
                # Compare against the verified seed-0 timing experiment, not a new target.
                expected={'iql':(440.3978684388567,100.,5.800768442243059),
                    'fixed_step':(593.5852852130774,20.093457943925234,.2605019688606262),
                    'dynamics_constant':(601.1627137141768,20.625,.2927152991294861),
                    'dynamics_adaptive':(575.7656293476466,29.72972972972973,.31880974769592285)}[mode]
                np.testing.assert_allclose([s['net_kwh'],s['worst_discomfort_pct'],s['worst_mean_violation_c']],expected,rtol=0,atol=1e-3,err_msg=f'Frozen benchmark regression: {mode}')
                print('Benchmark regression passed',flush=True)
            if window=='outage_demo':
                if s['outage_building_steps']!=45: raise AssertionError('Expected 15 outage steps in each of 3 buildings')
                if mode!='iql' and s['outage_fallback_n']!=45: raise AssertionError('Fallback count mismatch')
            s['window']=window
            for r in rr: r['window']=window
            rows.extend(rr);summaries.append(s)
            print({k:s[k] for k in ('window','controller','net_kwh','worst_discomfort_pct','worst_mean_violation_c','outage_building_steps','outage_fallback_n','outage_cooling_delivery_gap_thermal_kwh')},flush=True)
    a.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    write_csv(paths['trace'],rows);write_csv(paths['summary'],summaries)
    with paths['config'].open('x') as f:
        json.dump(dict(windows={w:WINDOWS[w] for w in windows},controllers=MODES,seed=cfg['seed'],checkpoint=str(model_path),
                       budget=.2,spacing=.05,deadband=1.5,calibration_outage_excluded=[389],envelopes=cfg['envelopes'],
                       outage_policy='Keep frozen IQL action for affected buildings; no normal-operation prediction on outage rows',
                       limitations='Simulation only. Original weather/seed, development/demo windows, not independent validation. Current comfort band is shared extra simulator metadata. Outage fallback is not optimized resilience. Requested cooling delivery gap is thermal, not total unserved electrical demand. Net electricity is not total delivered energy during outages. No safety guarantee.'),f,indent=2)
    print('Saved:',paths,flush=True)

if __name__=='__main__': main()
