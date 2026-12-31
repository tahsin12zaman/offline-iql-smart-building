#!/usr/bin/env python3
"""Frozen, normal-window temperature-shift stress test, not independent weather.

Fit exactly once on original seed-0 nominal development data. No target-scenario
fitting, calibration, threshold selection, or original source modifications.
Reuse timing-corrected controller and common, scenario-specific IQL prefixes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd

from evaluate_citylearn_iql_comfort_timing import (
    ROOT, current_labels, fit_envelopes, settings, rollout, report,
    measure, violation, write_csv,
)
from evaluate_citylearn_iql_counterfactual_transfer import load
from evaluate_citylearn_iql_local_response import FIT, fit_factual

START, STOP = 504, 719
DELTAS = (0., 1.5, 2.5)
TEMP_COLUMNS = ('outdoor_dry_bulb_temperature',
                'outdoor_dry_bulb_temperature_predicted_1',
                'outdoor_dry_bulb_temperature_predicted_2',
                'outdoor_dry_bulb_temperature_predicted_3')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_schema(source, destination, delta):
    if delta == 0:
        return source
    # Same semantics as repository create_weather_shift_scenario.py: change
    # actual outdoor temperature and three forecasts, leaving other files intact.
    shutil.copytree(source.parent, destination)
    weather = destination / 'weather.csv'
    df = pd.read_csv(weather)
    for col in TEMP_COLUMNS:
        x = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite weather: {col}')
        df[col] = x + delta
    df.to_csv(weather, index=False)
    orig = pd.read_csv(source.parent / 'weather.csv')
    new = pd.read_csv(weather)
    for col in TEMP_COLUMNS:
        np.testing.assert_allclose(new[col] - orig[col], delta, atol=1e-8, rtol=0)
    # Round-trip CSV serialization may introduce negligible float changes.
    pd.testing.assert_frame_equal(orig.drop(columns=list(TEMP_COLUMNS)),
                                  new.drop(columns=list(TEMP_COLUMNS)),
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    schema = destination / source.name
    obj = json.loads(schema.read_text())
    obj['root_directory'] = str(destination.resolve())
    schema.write_text(json.dumps(obj, indent=2))
    return schema


def frozen_specs():
    spec = [dict(name='iql', method='iql', timing='current', budget=0.,
                 margin_scale=0., gain=None, margin_mode='none', deadband=None)]
    # Exact current-timing configurations from the last completed experiment.
    spec.extend(s for s in settings(None) if s['timing'] == 'current')
    if [s['name'] for s in spec] != ['iql', 'fixed_db1.5_current',
         'factual_normal_constant_m1_current',
         'factual_normal_adaptive_asymmetric_m1_current']:
        raise ValueError('Frozen controller settings changed')
    for s in spec[1:]:
        if s['budget'] != .2 or s['gain'] is not None:
            raise ValueError('Frozen budget or gain changed')
    if spec[1]['deadband'] != 1.5 or spec[2]['margin_scale'] != 1. or spec[3]['margin_scale'] != 1.:
        raise ValueError('Frozen deadband or margin changed')
    return spec


def nominal_metadata(schema):
    from citylearn.citylearn import CityLearnEnv
    from collect_citylearn_action_outcomes import cooling_indices
    env = CityLearnEnv(str(schema.resolve()), central_agent=True)
    try:
        return (list(env.observation_names[0]), list(env.action_names[0]),
                np.asarray(cooling_indices(env)),
                np.asarray(env.action_space[0].low), np.asarray(env.action_space[0].high))
    finally:
        env.close()


def reference(args, policy, cfg, meta, spec):
    """Run original IQL to obtain a matched prefix, plus its baseline metrics.
    These target outcomes are only for replay verification and scoring, not fit.
    """
    from citylearn.citylearn import CityLearnEnv
    from collect_citylearn_action_outcomes import flatten, take_step, cooling_indices
    env = CityLearnEnv(str(args.schema.resolve()), central_agent=True)
    records, rows = [], []
    prev = None
    try:
        names, actions, ci_ref, low_ref, high_ref = meta
        if list(env.observation_names[0]) != names or list(env.action_names[0]) != actions:
            raise ValueError('Shift changed observation/action ordering')
        ci = np.asarray(cooling_indices(env))
        ti = np.asarray([i for i,n in enumerate(names) if n == 'indoor_dry_bulb_temperature'])
        oi = cfg['outage_indices']
        np.testing.assert_array_equal(ci, ci_ref)
        lo, hi = (np.asarray(env.action_space[0].low, dtype=np.float32),
                  np.asarray(env.action_space[0].high, dtype=np.float32))
        np.testing.assert_array_equal(lo, low_ref)
        np.testing.assert_array_equal(hi, high_ref)
        obs = flatten(env.reset(seed=cfg['seed']))
        for t in range(args.stop):
            action = np.asarray(policy.predict(obs.reshape(1,-1))[0], dtype=np.float32)
            if action.shape != lo.shape or not np.isfinite(action).all():
                raise ValueError('Invalid policy action')
            action = np.clip(action, lo, hi)
            if t >= args.start:
                if not np.all(obs[oi] == 0.):
                    raise ValueError(f'Outage in controlled window at {t}; no outage controller defined')
                labels = current_labels(env)
            row, obs = take_step(env, obs, action, episode=0, step=t,
                                 last_completed_temperature=prev)
            records.append(row)
            prev = row['post_action_temperature_c'].copy()
            if t >= args.start:
                m = measure(env, row['simulator_time_step'])
                for key in ('occupied', 'lower', 'upper'):
                    np.testing.assert_allclose(labels[key], m[key], atol=1e-6, rtol=0)
                for b,k in enumerate(ci):
                    temp, lower, upper = (float(m['temp'][b]), float(m['lower'][b]), float(m['upper'][b]))
                    rows.append(dict(controller='iql', method='iql', timing='current', budget=0., margin_scale=0.,
                        gain=None, margin_mode='none', deadband=None, step=t, building=b+1,
                        occupied=bool(m['occupied'][b]), temperature_c=temp, lower_c=lower, upper_c=upper,
                        violation_c=violation(temp,lower,upper), decision_occupied=bool(labels['occupied'][b]),
                        decision_lower_c=float(labels['lower'][b]), decision_upper_c=float(labels['upper'][b]),
                        occupancy_mismatch=False, bounds_mismatch=False, predicted_temperature_c=np.nan,
                        predicted_baseline_temperature_c=np.nan, margin_c=np.nan, margin_lower_c=np.nan,
                        margin_upper_c=np.nan, predicted_safe=False, had_feasible_candidate=False, false_safe=False,
                        baseline_cooling=float(action[k]), applied_cooling=float(action[k]), action_delta=0.,
                        positive_budget_hit=False, negative_budget_hit=False, cap_hit=False,
                        base_above_cap=bool(action[k]>min(float(hi[k]),float(cfg['training_cap']))+1e-7),
                        cooling_changed=False, noncooling_changed=False, reason='iql',
                        net_kwh=float(m['net'][b]), cooling_kwh=float(m['cooling'][b]),
                        cost=float(m['cost'][b]), carbon=float(m['carbon'][b])))
            if row['terminal'] and t+1 < args.stop:
                raise ValueError('Early termination')
        if len(rows) != 3*(args.stop-args.start):
            raise ValueError('Incomplete baseline')
        mapping = {'observations':'pre_observation', 'actions':'action'}
        for key in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'):
            mapping[key]=key
        d = {k:np.stack([r[v] for r in records]) for k,v in mapping.items()}
        d.update(cooling_action_indices=ci, indoor_observation_indices=ti)
        return d,rows
    finally:
        env.close()


def main():
    from evaluate_citylearn_models import load_dataset, build_and_load_algo
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-prefix', type=Path, required=True)
    a=p.parse_args()
    root=ROOT
    source=root/'external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json'
    nominal_path=root/'data/citylearn_iql_action_outcomes_v1.npz'
    dataset_path=root/'data/citylearn_logged_multi.npz'
    cfg_path=root/'results/citylearn_iql_local_response_v2_config.json'
    cal_path=root/'results/citylearn_iql_local_response_v2_predictions.csv'
    models=sorted((root/'results/trust_ensemble').glob('citylearn_iql_seed_*.d3'))
    seed0=root/'results/trust_ensemble/citylearn_iql_seed_0.d3'
    if len(models)!=5 or seed0 not in models:
        p.error('Expected five existing IQL seed checkpoints, including seed_0; no silent subset selection')
    paths={k:Path(str(a.out_prefix)+'_'+k+ext) for k,ext in [('summary','.csv'),('trace','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()):
        p.error('Refusing to overwrite existing output')
    a.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(cfg_path.read_text()); d=load(nominal_path)
    if tuple(cfg['fit_block'])!=FIT or tuple(cfg['test_block'])!=(START,STOP):
        raise ValueError('Unexpected original partitions')
    if Path(cfg['schema']).resolve()!=source.resolve() or Path(cfg['iql_data']).resolve()!=nominal_path.resolve():
        raise ValueError('Original calibration source mismatch')
    np.testing.assert_allclose(sorted(cfg['offsets']), [-.2,-.15,-.1,-.05,.05,.1,.15,.2], atol=1e-8,rtol=0)
    meta=nominal_metadata(source)
    cfg['outage_indices']=[i for i,n in enumerate(meta[0]) if n=='power_outage']
    np.testing.assert_array_equal(cfg['outage_indices'],[28,39,50])
    np.testing.assert_array_equal(d['cooling_action_indices'],meta[2])
    np.testing.assert_array_equal(d['indoor_observation_indices'],[i for i,n in enumerate(meta[0]) if n=='indoor_dry_bulb_temperature'])
    outage=d['observations'][:,cfg['outage_indices']]
    if not np.isin(outage,[0.,1.]).all(): raise ValueError('Invalid nominal outage signal')
    cfg['outage_steps']=np.flatnonzero(outage.any(axis=1)).tolist()
    if sorted(set(cfg['outage_steps'])&set(cfg['steps']['calibration'])) != [389]:
        raise ValueError('Nominal outage calibration changed')
    cfg['envelopes']=fit_envelopes(cal_path,cfg)
    factual=fit_factual(d)  # The ONLY fitting operation, on nominal seed 0.
    specs=frozen_specs()
    dataset,observations,actions=load_dataset(str(dataset_path))
    manifest=dict(start=START,stop=STOP,weather_shifts_c=list(DELTAS),environment_seed=cfg['seed'],
        checkpoints=[{'name':m.name,'sha256':digest(m)} for m in models],settings=specs,spacing=.05,
        local_slopes=cfg['local_slopes'],training_cap=cfg['training_cap'],envelopes=cfg['envelopes'],
        nominal_inputs={str(x.relative_to(root)):digest(x) for x in (source,source.parent/'weather.csv',nominal_path,dataset_path,cfg_path,cal_path)},
        source_scripts={x.name:digest(x) for x in (Path(__file__),root/'src_app/evaluate_citylearn_iql_comfort_timing.py',root/'src_app/evaluate_citylearn_iql_local_response.py',root/'src_app/evaluate_citylearn_iql_expanded_closedloop.py')},
        limitations='Frozen stress test after repeated nominal development, same underlying weather/buildings and environment seed; policy checkpoints are not independent weather replicates. Nominal seed 0 is a replication. Original normal-only controller aborts during controlled outages; no outage-specific controller. Current comfort band is additional simulator metadata shared by controllers. Cooling magnitude is energy proxy; realized energy measured. No independent-weather or safety guarantee.')
    rows=[]; reports=[]
    with tempfile.TemporaryDirectory(prefix='citylearn_frozen_weather_') as tmp:
        for delta in DELTAS:
            schema=make_schema(source,Path(tmp)/f'shift_{delta:g}',delta)
            args=SimpleNamespace(schema=schema,start=START,stop=STOP,spacing=.05)
            for model in models:
                label=f'{delta:+g}C / {model.stem}'
                print(f'Running {label}: original IQL reference',flush=True)
                policy=build_and_load_algo('iql',str(model),dataset,observations,actions)
                ref,base_rows=reference(args,policy,cfg,meta,specs[0])
                if delta==0. and model==seed0:
                    for k in ('observations','actions','post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'):
                        np.testing.assert_allclose(ref[k],d[k][:STOP],atol=1e-4,rtol=0,err_msg=f'Nominal seed-0 replication: {k}')
                for spec in specs:
                    if spec['method']=='iql': rr=base_rows
                    else:
                        print(f'Running {label}: {spec["name"]}',flush=True)
                        # The matched factual reference is used for prefix assertions only.
                        rr=rollout(args,spec,ref,policy,factual,cfg)
                    s=report(rr,spec,args)
                    for record in rr:
                        record.update(weather_shift_c=delta,checkpoint=model.stem)
                    s.update(weather_shift_c=delta,checkpoint=model.stem)
                    rows.extend(rr); reports.append(s)
                    print({k:s[k] for k in ('weather_shift_c','checkpoint','controller','net_kwh','worst_discomfort_pct','worst_mean_violation_c','false_safe_n','predicted_safe_n')},flush=True)
    if len(reports)!=len(DELTAS)*len(models)*len(specs): raise AssertionError('Incomplete factorial comparison')
    if len(rows)!=len(reports)*3*(STOP-START): raise AssertionError('Missing trace records')
    write_csv(paths['trace'],rows); write_csv(paths['summary'],reports)
    with paths['config'].open('x') as f: json.dump(manifest,f,indent=2)
    print('Saved:',paths,flush=True)


if __name__=='__main__': main()
