#!/usr/bin/env python3
"""Expanded-budget, nominal development-only comparison of IQL cooling controllers.

Requires the existing recovery_closedloop, local_response and counterfactual_transfer
scripts. The frozen IQL policy is never retrained. Uses completed simulator state,
not a sensor-only deployment interface. Margin scaling is a sensitivity analysis,
not a guarantee. The previously inspected 504:719 window is development data.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from evaluate_citylearn_iql_recovery_closedloop import (
    ROOT, measure, summarize, violation, write_csv,
)


def bounds(base, lo, hi, cap, budget):
    if not np.isfinite([base,lo,hi,cap,budget]).all() or lo>hi or budget<=0 or not lo-1e-6<=base<=hi+1e-6:
        raise ValueError('Invalid action bounds')
    ceiling=min(hi,cap)
    # Preserve the original action if it falls outside the learned support.
    if base>ceiling+1e-7 or ceiling<lo:
        return float(base),float(base)
    return max(lo,base-budget),min(ceiling,base+budget)


def candidate_grid(base, lo, hi, cap, budget, spacing):
    left,right=bounds(base,lo,hi,cap,budget)
    if left==right: return [float(base)]
    if not np.isfinite(spacing) or spacing<=0: raise ValueError('Invalid spacing')
    ds=np.arange(1,int(np.floor(budget/spacing+1e-9))+1)*spacing
    values=[float(base),float(left),float(right)]
    values.extend(float(np.clip(base+d,left,right)) for d in np.r_[-ds,ds])
    return sorted(set(values))


def select(base, baseline_temp, slope, lower, upper, lo, hi, cap, budget, spacing, margin):
    if not np.isfinite([baseline_temp,slope,lower,upper,margin]).all() or lower>upper or margin<0:
        raise ValueError('Invalid predictor input')
    if slope>=0 or base>min(hi,cap)+1e-7:
        return float(base),'outside_support',float(baseline_temp),False
    grid=candidate_grid(base,lo,hi,cap,budget,spacing)
    score=[(violation(baseline_temp+slope*(x-base),lower,upper,margin),x) for x in grid]
    safe=[x for v,x in score if v<=1e-9]
    if safe:
        chosen=min(safe); reason='predicted_feasible'
    else:
        v,chosen=min(score)
        if v>=violation(baseline_temp,lower,upper,margin)-1e-6:
            chosen=float(base); reason='no_predicted_improvement'
        else:
            reason='predicted_recovery'
    return chosen,reason,float(baseline_temp+slope*(chosen-base)),bool(safe)


def heuristic(base,temp,lower,upper,lo,hi,cap,budget,deadband,gain=None):
    # Same symmetric trigger as the previous fixed-step and proportional baselines.
    # Clamp the deadband for narrow comfort bands.
    db=min(deadband,max(0.,(upper-lower)/2))
    err=temp-(upper-db) if temp>upper-db else temp-(lower+db) if temp<lower+db else 0.
    adjustment=float(np.sign(err)*budget if gain is None else np.clip(gain*err,-budget,budget))
    left,right=bounds(base,lo,hi,cap,budget)
    return float(np.clip(base+adjustment,left,right))


def settings(args):
    for budget in args.budgets:
        for gain in [None]+args.gains:
            label='fixed_step' if gain is None else f'proportional_g{gain:g}'
            yield dict(name=f'{label}_b{budget:g}',method='fixed_step' if gain is None else 'proportional',budget=budget,gain=gain,margin_scale=0.)
        # Baseline predictor and building-specific response ablations at zero margin.
        for method in ('persistence_local','factual_pooled'):
            yield dict(name=f'{method}_b{budget:g}',method=method,budget=budget,gain=None,margin_scale=0.)
        for scale in args.margin_scales:
            yield dict(name=f'factual_local_b{budget:g}_m{scale:g}',method='factual_local',budget=budget,gain=None,margin_scale=scale)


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
        obs=flatten(env.reset(seed=cfg['seed']))
        for t in range(args.stop):
            proposed=np.clip(np.asarray(policy.predict(obs.reshape(1,-1))[0],dtype=np.float32),lo,hi)
            if proposed.shape!=lo.shape or not np.isfinite(proposed).all(): raise ValueError('Invalid IQL action')
            action=proposed.copy(); reasons=['iql']*len(ci)
            pred=np.full(len(ci),np.nan); baseline_pred=pred.copy(); margins=pred.copy()
            decision_occupied=[False]*len(ci); decision_lower=pred.copy(); decision_upper=pred.copy(); feasible=[False]*len(ci)
            if t<args.start:
                np.testing.assert_allclose(obs,d['observations'][t],atol=1e-4,rtol=0,err_msg=f'prefix observation {t}')
                np.testing.assert_allclose(proposed,d['actions'][t],atol=1e-5,rtol=0,err_msg=f'prefix action {t}')
                action=d['actions'][t].copy()
            else:
                state=measure(env,int(env.buildings[0].time_step)-1)
                np.testing.assert_allclose(prev,state['temp'],atol=1e-4,rtol=0)
                for b,k in enumerate(ci):
                    decision_occupied[b]=bool(state['occupied'][b]); decision_lower[b]=float(state['lower'][b]); decision_upper[b]=float(state['upper'][b])
                    if not decision_occupied[b]: continue
                    base=float(proposed[k]); lower=decision_lower[b]; upper=decision_upper[b]; temp=float(prev[b]); l=float(lo[k]); h=float(hi[k])
                    if method in ('fixed_step','proportional'):
                        action[k]=heuristic(base,temp,lower,upper,l,h,cap,budget,args.deadband,spec['gain'])
                        reasons[b]=method
                    else:
                        baseline=temp
                        if method.startswith('factual'):
                            # Same five causal features as fit_factual and verified v1 rollout.
                            x=np.array([[temp,temp-float(prevprev[b]),base,float(prevact[k]),float(obs[ti[b]])]])
                            baseline+=float(factual[b].predict(x)[0])
                        slope=float(np.mean(slopes) if method=='factual_pooled' else slopes[b])
                        margin=scale*float(cfg['calibration_max_abs_error_c'][f'IQLFactualPlusLocalDelta:B{b+1}']) if scale else 0.
                        selected,reason,_,had_feasible=select(base,baseline,slope,lower,upper,l,h,cap,budget,args.spacing,margin)
                        action[k]=selected; reasons[b]=reason; feasible[b]=had_feasible
                        baseline_pred[b]=baseline; margins[b]=margin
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
                for b,k in enumerate(ci):
                    delta=float(action[k]-proposed[k]); v=violation(m['temp'][b],m['lower'][b],m['upper'][b])
                    predicted_safe=bool(np.isfinite(pred[b]) and decision_lower[b]+margins[b]<=pred[b]<=decision_upper[b]-margins[b])
                    rows.append(dict(controller=name,method=method,budget=budget,margin_scale=scale,gain=spec['gain'],step=t,building=b+1,
                        occupied=bool(m['occupied'][b]),temperature_c=float(m['temp'][b]),lower_c=float(m['lower'][b]),upper_c=float(m['upper'][b]),violation_c=v,
                        decision_occupied=decision_occupied[b],decision_lower_c=decision_lower[b],decision_upper_c=decision_upper[b],
                        predicted_temperature_c=pred[b],predicted_baseline_temperature_c=baseline_pred[b],margin_c=margins[b],predicted_safe=predicted_safe,had_feasible_candidate=feasible[b],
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
    s.update(method=spec['method'],budget=spec['budget'],margin_scale=spec['margin_scale'],gain=spec['gain'])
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
    s['recovery_n']=sum(r['reason']=='predicted_recovery' for r in predicted)
    s['empirical_margin_coverage']=float(np.mean([abs(r['predicted_temperature_c']-r['temperature_c'])<=r['margin_c']+1e-9 for r in predicted])) if predicted else None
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
    p.add_argument('--budgets',type=float,nargs='+',default=[.20]); p.add_argument('--spacing',type=float,default=.05)
    p.add_argument('--gains',type=float,nargs='+',default=[.025,.05,.10,.20]); p.add_argument('--deadband',type=float,default=.5)
    p.add_argument('--margin-scales',type=float,nargs='+',default=[0.,.25,.5,1.])
    args=p.parse_args()
    cfg=json.loads(args.config.read_text()); d=load(args.iql_data)
    offsets=np.array(cfg['offsets'],float)
    if not np.allclose(sorted(offsets),[-.2,-.15,-.10,-.05,.05,.10,.15,.2],atol=1e-8,rtol=0): p.error('Use expanded v2 calibration')
    if tuple(cfg['fit_block'])!=FIT or not 504<=args.start<args.stop<=min(719,len(d['actions'])): p.error('Require original fit block and development window [504,719)')
    if Path(cfg['schema']).resolve()!=args.schema.resolve() or Path(cfg['iql_data']).resolve()!=args.iql_data.resolve(): p.error('Use same nominal schema and IQL trajectory as calibration')
    if any(not np.isfinite(x) or not 0<x<=.2 for x in args.budgets) or len(set(args.budgets))!=len(args.budgets): p.error('Budgets must be distinct and in (0,.20]')
    if any(not np.isfinite(x) or x<=0 for x in args.gains) or len(set(args.gains))!=len(args.gains): p.error('Invalid gains')
    if any(not np.isfinite(x) or not 0<=x<=1 for x in args.margin_scales) or len(set(args.margin_scales))!=len(args.margin_scales): p.error('Invalid margin scales')
    if not np.isfinite(args.spacing) or args.spacing<=0 or args.spacing>min(args.budgets) or not np.isfinite(args.deadband) or args.deadband<0: p.error('Invalid spacing or deadband')
    if len(cfg['local_slopes'])!=3 or not np.isfinite(cfg['local_slopes']).all() or not np.all(np.asarray(cfg['local_slopes'])<0): p.error('Invalid local slopes')
    if not 0<float(cfg['training_cap'])<=1: p.error('Invalid action cap')
    for b in range(1,4):
        m=float(cfg['calibration_max_abs_error_c'][f'IQLFactualPlusLocalDelta:B{b}'])
        if not np.isfinite(m) or m<0: p.error('Invalid empirical margin')
    specs=list(settings(args))
    paths={k:Path(str(args.out_prefix)+'_'+k+ext) for k,ext in [('trace','.csv'),('summary','.csv'),('config','.json')]}
    if any(x.exists() for x in paths.values()): p.error('Refusing to overwrite existing results')
    factual=fit_factual(d)
    dataset,observations,actions=load_dataset(str(args.data)); policy=build_and_load_algo('iql',str(args.model),dataset,observations,actions)
    rows=[]; reports=[]
    for spec in specs:
        print(f"Running {spec['name']}",flush=True)
        rr=rollout(args,spec,d,policy,factual,cfg); rows.extend(rr); s=report(rr,spec,args); reports.append(s)
        print({k:s[k] for k in ('controller','net_kwh','worst_discomfort_pct','worst_mean_violation_c','B1_positive_budget_hit_pct','selected_prediction_mae_c','predicted_safe_n','false_safe_n','recovery_n')},flush=True)
    args.out_prefix.parent.mkdir(parents=True,exist_ok=True); write_csv(paths['trace'],rows); write_csv(paths['summary'],reports)
    with paths['config'].open('x') as f:
        json.dump(dict(start=args.start,stop=args.stop,settings=specs,spacing=args.spacing,deadband=args.deadband,cap=cfg['training_cap'],slopes=cfg['local_slopes'],source_config=str(args.config),model=str(args.model),limitations='Repeated nominal development window; same weather and IQL seed; same IQL prefix; completed-state oracle-assisted guardrails, previous occupancy and bounds used for selection; actual current labels for evaluation. Candidate cooling magnitude is an energy proxy. Expanded action response calibrated under IQL trajectories, not independently validated for joint or sustained interventions. Margin scaling is exploratory, not a coverage or safety guarantee. No claim of independent testing or final tuning.'),f,indent=2)
    print('Saved:',paths)

if __name__=='__main__': main()
