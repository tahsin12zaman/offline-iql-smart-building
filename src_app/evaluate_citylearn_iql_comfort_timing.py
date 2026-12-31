#!/usr/bin/env python3
"""Paired decision-time comfort-label ablation on the nominal development window.
Current occupancy and setpoint are observed; current comfort band is additional
simulator metadata, supplied equally to all controllers. No future temperatures,
no outage controller, no independent test or safety guarantee.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_citylearn_iql_expanded_closedloop import ROOT, measure, summarize, violation, write_csv, bounds, candidate_grid, heuristic

EDGES=np.array([.05,.10,.15,.20])+1e-6

def fit_envelopes(path,cfg):
    df=pd.read_csv(path)
    cal=df.loc[df['split'].eq('calibration')].copy()
    if set(cal.step)!=set(cfg['steps']['calibration']): raise ValueError('Calibration decision points mismatch')
    if not cal.step.between(cfg['calibration_block'][0],cfg['calibration_block'][1]-1).all(): raise ValueError('Calibration partition mismatch')
    # Exclude entire calibration decision points with any building in outage,
    # based on the observed pre-action outage signal, never on residual size.
    omitted=set(cfg['outage_steps']) & set(cfg['steps']['calibration'])
    cal=cal.loc[~cal.step.isin(omitted)].copy()
    normal_steps=set(cfg['steps']['calibration'])-omitted
    if len(normal_steps)<3: raise ValueError('Insufficient normal calibration decision points')
    result={}
    for method,model in [('factual_local','IQLFactualPlusLocalDelta'),('persistence_local','PersistencePlusLocalDelta'),('factual_pooled','IQLFactualPlusLocalDelta')]:
        sub=cal.loc[cal.model.eq(model)].copy()
        if sub.duplicated(['step','building','candidate_action']).any(): raise ValueError('Duplicate calibration pairs')
        if method=='factual_pooled':
            sub['predicted_temperature_c']=sub.predicted_baseline_c+np.mean(cfg['local_slopes'])*sub.action_delta
        sub['residual']=sub.actual_temperature_c-sub.predicted_temperature_c
        result[method]={}
        for b in range(1,4):
            g=sub.loc[sub.building.eq(b)]
            if set(g.step)!=normal_steps or not np.isfinite(g[['residual','action_delta']]).all().all(): raise ValueError('Incomplete calibration')
            if (g.action_delta.abs()>EDGES[-1]).any(): raise ValueError('Outside validated adjustment range')
            rows=[]
            for edge in EDGES:
                h=g.loc[g.action_delta.abs()<=edge]
                # cumulative maximum: retain all smaller magnitudes; avoid unsupported interpolation
                if h.empty or h.step.nunique()<3: raise ValueError('Insufficient calibration groups')
                rows.append([float(max(0.,-h.residual.min())),float(max(0.,h.residual.max())),int(len(h)),int(h.step.nunique())])
            result[method][str(b)]=rows
    return result

def margin_for(delta,envelope,mode,scale):
    if abs(delta)>EDGES[-1]: raise ValueError('Adjustment exceeds calibration range')
    if mode=='none' or scale==0: return 0.,0.
    idx=min(3,int(np.searchsorted(EDGES,abs(delta))))
    row=envelope[-1] if mode=='constant' else envelope[idx]
    ml,mu=map(float,row[:2])
    if mode in ('constant','adaptive_symmetric'): ml=mu=max(ml,mu)
    elif mode!='adaptive_asymmetric': raise ValueError('Unknown margin mode')
    return scale*ml,scale*mu

def select_adaptive(base,baseline,slope,lower,upper,lo,hi,cap,budget,spacing,envelope,mode,scale):
    if not np.isfinite([baseline,slope,lower,upper,scale]).all() or lower>upper or scale<0: raise ValueError('Invalid predictor input')
    if slope>=0 or base>min(hi,cap)+1e-7: return float(base),'outside_support',float(baseline),False
    def score(x):
        t=baseline+slope*(x-base)
        ml,mu=margin_for(x-base,envelope,mode,scale)
        return max(0.,lower-(t-ml),(t+mu)-upper)
    grid=candidate_grid(base,lo,hi,cap,budget,spacing)
    scored=[(score(x),x) for x in grid]
    safe=[x for v,x in scored if v<=1e-9]
    if safe: chosen=min(safe); reason='predicted_feasible'
    else:
        v,chosen=min(scored)
        if v>=score(base)-1e-6: chosen=float(base); reason='no_predicted_improvement'
        else: reason='predicted_recovery'
    return chosen,reason,float(baseline+slope*(chosen-base)),bool(safe)

def settings(args):
    for timing in ('previous', 'current'):
        for label,method,mode,scale in [
            ('fixed_db1.5','fixed_step','none',0.),
            ('factual_normal_constant_m1','factual_local','constant',1.),
            ('factual_normal_adaptive_asymmetric_m1','factual_local','adaptive_asymmetric',1.)]:
            yield dict(name=f'{label}_{timing}',method=method,budget=.2,gain=None,
                       margin_scale=scale,margin_mode=mode,deadband=1.5 if method=='fixed_step' else .5,
                       timing=timing)


def current_labels(env):
    # Read only current exogenous comfort requirements, never current temperature
    # or future outputs. Current band is extra metadata shared by every controller.
    out={k:[] for k in ('occupied','lower','upper')}
    for b in env.buildings:
        t=int(b.time_step)
        active=b.observations(normalize=False,periodic_normalization=False)
        occ=float(active['occupant_count'])
        sp=float(active['indoor_dry_bulb_temperature_cooling_set_point'])
        band=float(b.comfort_band[t])
        if not np.isfinite([occ,sp,band]).all() or band<0: raise ValueError('Invalid current labels')
        np.testing.assert_allclose([occ,sp],[b.occupant_count[t],b.indoor_dry_bulb_temperature_cooling_set_point[t]],atol=1e-6,rtol=0)
        out['occupied'].append(occ>0); out['lower'].append(sp-band); out['upper'].append(sp+band)
    return {k:np.asarray(v) for k,v in out.items()}


def rollout(args, spec, d, policy, factual, cfg):
    from citylearn.citylearn import CityLearnEnv
    from collect_citylearn_action_outcomes import flatten,take_step,cooling_indices
    env=CityLearnEnv(str(args.schema.resolve()),central_agent=True)
    rows=[]; prev=None; prevprev=None; prevact=None
    name=spec['name']; method=spec['method']; budget=spec['budget']; scale=spec['margin_scale']
    cap=float(cfg['training_cap']); slopes=np.asarray(cfg['local_slopes'],float)
    try:
        ci=np.asarray(cooling_indices(env)); ti=np.asarray(d['indoor_observation_indices'])
        if not np.array_equal(ci,d['cooling_action_indices']) or len(ci)!=3 or len(ti)!=3:
            raise ValueError('Action/observation mapping mismatch')
        lo,hi=map(lambda x:np.asarray(x,dtype=np.float32),(env.action_space[0].low,env.action_space[0].high))
        others=np.setdiff1d(np.arange(len(lo)),ci)
        oi=[i for i,n in enumerate(env.observation_names[0]) if n=='power_outage']
        if oi!=cfg['outage_indices'] or len(oi)!=len(ci): raise ValueError('Outage observation mapping mismatch')
        obs=flatten(env.reset(seed=cfg['seed']))
        for t in range(args.stop):
            proposed=np.clip(np.asarray(policy.predict(obs.reshape(1,-1))[0],dtype=np.float32),lo,hi)
            if proposed.shape!=lo.shape or not np.isfinite(proposed).all(): raise ValueError('Invalid IQL action')
            action=proposed.copy(); reasons=['iql']*len(ci)
            pred=np.full(len(ci),np.nan); baseline_pred=pred.copy(); margins=pred.copy(); margins_low=pred.copy()
            decision_occupied=[False]*len(ci); decision_lower=pred.copy(); decision_upper=pred.copy(); feasible=[False]*len(ci)
            if t<args.start:
                np.testing.assert_allclose(obs,d['observations'][t],atol=1e-4,rtol=0,err_msg=f'prefix observation {t}')
                np.testing.assert_allclose(proposed,d['actions'][t],atol=1e-5,rtol=0,err_msg=f'prefix action {t}')
                action=d['actions'][t].copy()
            else:
                # Normal-only evaluation: fail explicitly rather than pretending this
                # calibration applies during an outage or silently selecting on future data.
                signal=np.asarray(obs[oi],float)
                if not np.isfinite(signal).all() or not np.all(signal==0):
                    raise ValueError(f'Outage or invalid outage signal at controlled step {t}: {signal}')
                state=measure(env,int(env.buildings[0].time_step)-1)
                np.testing.assert_allclose(prev,state['temp'],atol=1e-4,rtol=0)
                current=current_labels(env)
                labels=current if spec['timing']=='current' else state
                for b,k in enumerate(ci):
                    decision_occupied[b]=bool(labels['occupied'][b]); decision_lower[b]=float(labels['lower'][b]); decision_upper[b]=float(labels['upper'][b])
                    if not decision_occupied[b]: continue
                    base=float(proposed[k]); lower=decision_lower[b]; upper=decision_upper[b]; temp=float(prev[b]); l=float(lo[k]); h=float(hi[k])
                    if method in ('fixed_step','proportional'):
                        action[k]=heuristic(base,temp,lower,upper,l,h,cap,budget,spec['deadband'],spec['gain'])
                        reasons[b]=method
                    else:
                        baseline=temp
                        if method.startswith('factual'):
                            # Same five causal features as fit_factual and verified v1 rollout.
                            x=np.array([[temp,temp-float(prevprev[b]),base,float(prevact[k]),float(obs[ti[b]])]])
                            baseline+=float(factual[b].predict(x)[0])
                        slope=float(np.mean(slopes) if method=='factual_pooled' else slopes[b])
                        envelope=cfg['envelopes'][method][str(b+1)]
                        selected,reason,_,had_feasible=select_adaptive(base,baseline,slope,lower,upper,l,h,cap,budget,args.spacing,envelope,spec['margin_mode'],scale)
                        action[k]=selected; reasons[b]=reason; feasible[b]=had_feasible
                        baseline_pred[b]=baseline
                        margins_low[b],margins[b]=margin_for(float(action[k])-base,envelope,spec['margin_mode'],scale)
                        pred[b]=baseline+slope*(float(action[k])-base)
                if not np.array_equal(action[others],proposed[others]): raise AssertionError('Noncooling action changed')
                if np.any(np.abs(action[ci]-proposed[ci])>budget+1e-6): raise AssertionError('Exceeded budget')
                for k in ci:
                    if float(proposed[k])<=min(float(hi[k]),cap)+1e-7 and float(action[k])>min(float(hi[k]),cap)+1e-6:
                        raise AssertionError('Exceeded cap')
            if np.any(action<lo-1e-6) or np.any(action>hi+1e-6): raise AssertionError('Invalid joint action')
            row,nextobs=take_step(env,obs,action,episode=0,step=t,last_completed_temperature=prev)
            if t<args.start:
                for key in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand'):
                    np.testing.assert_allclose(row[key],d[key][t],atol=1e-4,rtol=0,err_msg=f'prefix {key} {t}')
            if t>=args.start:
                m=measure(env,row['simulator_time_step'])
                for key in ('occupied','lower','upper'):
                    np.testing.assert_allclose(current[key],m[key],atol=1e-6,rtol=0,err_msg=f'Current label alignment {key}, step {t}')
                for b,k in enumerate(ci):
                    delta=float(action[k]-proposed[k]); v=violation(m['temp'][b],m['lower'][b],m['upper'][b])
                    predicted_safe=bool(np.isfinite(pred[b]) and decision_lower[b]+margins_low[b]<=pred[b]<=decision_upper[b]-margins[b])
                    rows.append(dict(controller=name,method=method,timing=spec['timing'],budget=budget,margin_scale=scale,gain=spec['gain'],step=t,building=b+1,
                        occupied=bool(m['occupied'][b]),temperature_c=float(m['temp'][b]),lower_c=float(m['lower'][b]),upper_c=float(m['upper'][b]),violation_c=v,
                        decision_occupied=decision_occupied[b],decision_lower_c=decision_lower[b],decision_upper_c=decision_upper[b],
                        occupancy_mismatch=bool(decision_occupied[b]!=m['occupied'][b]),
                        bounds_mismatch=bool(abs(decision_lower[b]-m['lower'][b])>1e-6 or abs(decision_upper[b]-m['upper'][b])>1e-6),
                        predicted_temperature_c=pred[b],predicted_baseline_temperature_c=baseline_pred[b],margin_c=margins[b],margin_lower_c=margins_low[b],margin_upper_c=margins[b],margin_mode=spec['margin_mode'],deadband=spec['deadband'],predicted_safe=predicted_safe,had_feasible_candidate=feasible[b],
                        false_safe=bool(predicted_safe and m['occupied'][b] and v>0),baseline_cooling=float(proposed[k]),applied_cooling=float(action[k]),action_delta=delta,
                        positive_budget_hit=bool(np.isclose(delta,budget,atol=1e-6,rtol=0)),negative_budget_hit=bool(np.isclose(delta,-budget,atol=1e-6,rtol=0)),
                        cap_hit=bool(np.isclose(action[k],min(hi[k],cap),atol=1e-6,rtol=0)),base_above_cap=bool(proposed[k]>min(hi[k],cap)+1e-7),
                        cooling_changed=bool(abs(delta)>1e-6),noncooling_changed=False,reason=reasons[b],net_kwh=float(m['net'][b]),cooling_kwh=float(m['cooling'][b]),cost=float(m['cost'][b]),carbon=float(m['carbon'][b])))
            prevprev,prev,prevact=prev,row['post_action_temperature_c'].copy(),action.copy()
            obs=nextobs
            if row['terminal'] and t+1<args.stop: raise ValueError('Early termination')
        if len(rows)!=(args.stop-args.start)*len(ci): raise AssertionError('Missing rows')
        return rows
    finally: env.close()


def report(rows,spec,args):
    s=summarize(rows,spec['name'],args.start,args.stop)
    s.update(method=spec['method'],timing=spec['timing'],budget=spec['budget'],margin_scale=spec['margin_scale'],gain=spec['gain'],margin_mode=spec['margin_mode'],deadband=spec['deadband'])
    occ=[r for r in rows if r['occupied']]
    s['all_occupied_discomfort_pct']=100*float(np.mean([r['violation_c']>0 for r in occ])) if occ else None
    s['all_occupied_mean_violation_c']=float(np.mean([r['violation_c'] for r in occ])) if occ else None
    for b in range(1,4):
        rr=[r for r in occ if r['building']==b]
        for key in ('positive_budget_hit','negative_budget_hit','cap_hit','base_above_cap'):
            s[f'B{b}_{key}_pct']=100*float(np.mean([r[key] for r in rr])) if rr else None
    predicted=[r for r in occ if np.isfinite(r['predicted_temperature_c'])]
    safe=[r for r in predicted if r['predicted_safe']]
    s['occupied_prediction_n']=len(predicted)
    s['selected_prediction_mae_c']=float(np.mean([abs(r['predicted_temperature_c']-r['temperature_c']) for r in predicted])) if predicted else None
    s['predicted_safe_n']=len(safe); s['false_safe_n']=sum(r['false_safe'] for r in safe)
    s['false_safe_rate']=s['false_safe_n']/len(safe) if safe else None
    s['occupancy_mismatch_n']=sum(r['occupancy_mismatch'] for r in rows)
    s['bounds_mismatch_n']=sum(r['bounds_mismatch'] for r in rows)
    s['false_safe_due_to_bounds_n']=sum(r['false_safe'] and r['decision_lower_c']<=r['temperature_c']<=r['decision_upper_c'] for r in safe)
    s['recovery_n']=sum(r['reason']=='predicted_recovery' for r in predicted)
    s['empirical_margin_coverage']=float(np.mean([-r['margin_lower_c']-1e-9<=r['temperature_c']-r['predicted_temperature_c']<=r['margin_upper_c']+1e-9 for r in predicted])) if predicted else None
    return s


def main():
    from evaluate_citylearn_iql_local_response import fit_factual,FIT
    from evaluate_citylearn_iql_counterfactual_transfer import load
    from evaluate_citylearn_models import load_dataset,build_and_load_algo
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema',type=Path,default=ROOT/'external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json')
    p.add_argument('--iql-data',type=Path,default=ROOT/'data/citylearn_iql_action_outcomes_v1.npz')
    p.add_argument('--data',type=Path,default=ROOT/'data/citylearn_logged_multi.npz')
    p.add_argument('--model',type=Path,default=ROOT/'results/trust_ensemble/citylearn_iql_seed_0.d3')
    p.add_argument('--config',type=Path,default=ROOT/'results/citylearn_iql_local_response_v2_config.json')
    p.add_argument('--out-prefix',type=Path,required=True)
    p.add_argument('--start',type=int,default=504); p.add_argument('--stop',type=int,default=719)
    p.add_argument('--spacing',type=float,default=.05)
    p.add_argument('--calibration-predictions',type=Path,default=ROOT/'results/citylearn_iql_local_response_v2_predictions.csv')
    args=p.parse_args()
    cfg=json.loads(args.config.read_text()); d=load(args.iql_data)
    offsets=np.array(cfg['offsets'],float)
    if not np.allclose(sorted(offsets),[-.2,-.15,-.10,-.05,.05,.10,.15,.2],atol=1e-8,rtol=0): p.error('Use expanded v2 calibration')
    if tuple(cfg['fit_block'])!=FIT or not 504<=args.start<args.stop<=min(719,len(d['actions'])): p.error('Require original fit block and development window [504,719)')
    if Path(cfg['schema']).resolve()!=args.schema.resolve() or Path(cfg['iql_data']).resolve()!=args.iql_data.resolve(): p.error('Use same nominal schema and IQL trajectory as calibration')
    if not np.isfinite(args.spacing) or not 0<args.spacing<=.2: p.error('Invalid spacing')
    if len(cfg['local_slopes'])!=3 or not np.isfinite(cfg['local_slopes']).all() or not np.all(np.asarray(cfg['local_slopes'])<0): p.error('Invalid local slopes')
    if not 0<float(cfg['training_cap'])<=1: p.error('Invalid action cap')
    for b in range(1,4):
        m=float(cfg['calibration_max_abs_error_c'][f'IQLFactualPlusLocalDelta:B{b}'])
        if not np.isfinite(m) or m<0: p.error('Invalid empirical margin')
    from citylearn.citylearn import CityLearnEnv
    env=CityLearnEnv(str(args.schema.resolve()),central_agent=True)
    try:
        names=env.observation_names[0]
        oi=[i for i,n in enumerate(names) if n=='power_outage']
        if len(names)!=d['observations'].shape[1] or len(oi)!=3: p.error('Outage mapping mismatch')
    finally: env.close()
    outage=np.asarray(d['observations'][:,oi],float)
    if not np.isin(outage,[0.,1.]).all(): p.error('Expected binary outage observations')
    if outage[args.start:args.stop].any(): p.error('Normal-only development window contains outage')
    cfg['outage_indices']=oi
    cfg['outage_steps']=np.flatnonzero(outage.any(axis=1)).tolist()
    omitted=sorted(set(cfg['outage_steps']) & set(cfg['steps']['calibration']))
    if not omitted: p.error('No outage calibration groups to ablate')
    cfg['envelopes']=fit_envelopes(args.calibration_predictions,cfg)
    print('Outage observation indices:',oi,flush=True)
    print('Excluded outage calibration steps:',omitted,flush=True)
    print('Normal calibration steps:',sorted(set(cfg['steps']['calibration'])-set(omitted)),flush=True)
    print('Normal factual calibration envelopes:',cfg['envelopes']['factual_local'],flush=True)
    specs=list(settings(args))
    paths={k:Path(str(args.out_prefix)+'_'+k+ext) for k,ext in [('trace','.csv'),('summary','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite existing results')
    factual=fit_factual(d)
    dataset,observations,actions=load_dataset(str(args.data)); policy=build_and_load_algo('iql',str(args.model),dataset,observations,actions)
    rows=[]; reports=[]
    for spec in specs:
        print(f"Running {spec['name']}",flush=True)
        rr=rollout(args,spec,d,policy,factual,cfg); rows.extend(rr); s=report(rr,spec,args); reports.append(s)
        print({k:s[k] for k in ('controller','net_kwh','worst_discomfort_pct','worst_mean_violation_c','B1_positive_budget_hit_pct','selected_prediction_mae_c','predicted_safe_n','false_safe_n','recovery_n','occupancy_mismatch_n','bounds_mismatch_n','false_safe_due_to_bounds_n')},flush=True)
    args.out_prefix.parent.mkdir(parents=True,exist_ok=True); write_csv(paths['trace'],rows); write_csv(paths['summary'],reports)
    with paths['config'].open('x') as f:
        json.dump(dict(start=args.start,stop=args.stop,settings=specs,spacing=args.spacing,envelopes=cfg['envelopes'],calibration_predictions=str(args.calibration_predictions),outage_indices=oi,outage_steps=cfg['outage_steps'],excluded_calibration_steps=omitted,normal_calibration_steps=sorted(set(cfg['steps']['calibration'])-set(omitted)),cap=cfg['training_cap'],slopes=cfg['local_slopes'],source_config=str(args.config),model=str(args.model),limitations='Normal-operation empirical error envelopes exclude decision points with an observed outage; evaluation aborts if an outage occurs during control; four normal calibration decision points in the original run; no outage controller; scaling is exploratory; paired previous versus current occupancy and bounds; current occupancy/setpoint observed, current comfort band is additional simulator metadata equally available to every controller; current labels verified against completed action-time labels; no future labels or current/future realized temperature used for selection; repeated nominal development window; same weather and IQL seed; same IQL prefix; previous completed simulator temperatures used for selection. Candidate cooling magnitude is an energy proxy. Expanded action response calibrated under IQL trajectories, not independently validated for joint or sustained interventions. Margin scaling is exploratory, not a coverage or safety guarantee. No claim of independent testing or final tuning.'),f,indent=2)
    print('Saved:',paths)

if __name__=='__main__': main()
