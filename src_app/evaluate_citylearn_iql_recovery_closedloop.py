#!/usr/bin/env python3
"""First closed-loop nominal development diagnostic. Not a final safety test."""
from __future__ import annotations
import argparse, json, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTROLLERS = (
    "iql", "basic_rbc", "reactive_rbc", "proactive_rbc",
    "bounded_proactive_rbc", "fixed_step", "proportional",
    "persistence_local", "factual_local", "factual_local_margin",
    "persistence_local_margin", "factual_pooled",
)

def violation(temp, lower, upper, margin=0.):
    return max(0., lower-(temp-margin), (temp+margin)-upper)

def choose_predictive(base, baseline_temp, slope, lower, upper, lo, hi,
                      cap, margin=0., max_change=.05):
    """Use only local candidate support; lower cooling is an energy proxy.
    If no robustly feasible action exists, improve worst predicted violation.
    This is a heuristic, not a safety guarantee.
    """
    if base < lo-1e-6 or base > hi+1e-6:
        raise ValueError("Base action outside bounds")
    if not np.isfinite([base,baseline_temp,slope,lower,upper,lo,hi,cap,margin]).all():
        raise ValueError("Nonfinite selector input")
    if lower > upper or margin < 0 or max_change <= 0:
        raise ValueError("Invalid comfort band or margin")
    if base > min(hi,cap)+1e-7 or slope >= 0:
        return float(base), "outside_support"
    grid = sorted(set([float(base)] + [
        float(np.clip(base+d,lo,min(hi,cap)))
        for d in (-max_change,-max_change/2,max_change/2,max_change)]))
    scored = [(violation(baseline_temp+slope*(x-base),lower,upper,margin),x)
              for x in grid]
    safe = [x for v,x in scored if v <= 1e-9]
    if safe:
        return min(safe), "predicted_feasible"
    v,x = min(scored)
    if v < violation(baseline_temp,lower,upper,margin)-1e-6:
        return x, "predicted_recovery"
    return float(base), "no_predicted_improvement"

def bounded(base, target, lo, hi, cap, limit):
    if base > min(hi,cap)+1e-7:
        return float(base)
    return float(np.clip(target,max(lo,base-limit),min(hi,cap,base+limit)))

def measure(env, k):
    def val(name):
        a = np.array([getattr(b,name)[k] for b in env.buildings],float)
        if not np.isfinite(a).all(): raise ValueError(f"Nonfinite {name} at {k}")
        return a
    st = val("indoor_dry_bulb_temperature_cooling_set_point")
    band = val("comfort_band")
    return dict(temp=val("indoor_dry_bulb_temperature"), lower=st-band,
                upper=st+band, occupied=val("occupant_count")>0,
                cooling=val("cooling_electricity_consumption"),
                net=val("net_electricity_consumption"),
                cost=val("net_electricity_consumption_cost"),
                carbon=val("net_electricity_consumption_emission"))

def summarize(rows, controller, start, stop):
    out=dict(controller=controller,start=start,stop=stop,steps=len(rows)//3)
    rr=np.array([r["net_kwh"] for r in rows]).reshape(-1,3)
    out.update(net_kwh=float(rr.sum()),grid_import_kwh=float(np.maximum(rr.sum(axis=1),0).sum()),
               district_peak_kwh_per_step=float(rr.sum(axis=1).max()),
               cooling_kwh=sum(r["cooling_kwh"] for r in rows),
               cost=sum(r["cost"] for r in rows),carbon=sum(r["carbon"] for r in rows),
               changed_cooling=sum(r["cooling_changed"] for r in rows),
               noncooling_changed_steps=sum(r["noncooling_changed"] for r in rows if r["building"]==1))
    rates=[]; degrees=[]
    for b in sorted({r["building"] for r in rows}):
        occ=[r for r in rows if r["building"]==b and r["occupied"]]
        if not occ: continue
        p=f"B{b}_"
        v=[r["violation_c"] for r in occ]
        out[p+"occupied"]=len(occ)
        out[p+"discomfort_pct"]=100*np.mean(np.array(v)>0)
        out[p+"overheat_pct"]=100*np.mean([r["temperature_c"]>r["upper_c"] for r in occ])
        out[p+"overcool_pct"]=100*np.mean([r["temperature_c"]<r["lower_c"] for r in occ])
        out[p+"mean_violation_c"]=float(np.mean(v))
        rates.append(out[p+"discomfort_pct"]); degrees.append(out[p+"mean_violation_c"])
    out["worst_discomfort_pct"]=float(max(rates)) if rates else float("nan")
    out["worst_mean_violation_c"]=float(max(degrees)) if degrees else float("nan")
    return out

def rollout(args, name, start, stop, d, policy, factual, slopes, cfg):
    from citylearn.citylearn import CityLearnEnv
    from citylearn.agents.rbc import BasicRBC
    from collect_citylearn_action_outcomes import flatten,take_step,cooling_indices
    env=CityLearnEnv(str(args.schema.resolve()),central_agent=True)
    rows=[]; prev=None; prevprev=None; prevact=None
    try:
        ci=np.asarray(cooling_indices(env)); ti=np.asarray(d["indoor_observation_indices"])
        if not np.array_equal(ci,d["cooling_action_indices"]): raise ValueError("Action mapping mismatch")
        lo,hi=map(lambda x:np.asarray(x,dtype=np.float32), (env.action_space[0].low,env.action_space[0].high))
        others=np.setdiff1d(np.arange(len(lo)),ci)
        rbc=BasicRBC(env)
        rawobs=env.reset(seed=cfg["seed"]); obs=flatten(rawobs)
        cap=float(cfg["training_cap"]); pooled=float(np.mean(slopes))
        for t in range(stop):
            proposed=np.clip(np.asarray(policy.predict(obs.reshape(1,-1))[0],dtype=np.float32),lo,hi)
            if proposed.shape!=lo.shape or not np.isfinite(proposed).all(): raise ValueError("Bad IQL action")
            action=proposed.copy(); reasons=["iql"]*len(ci)
            pred=[float("nan")]*len(ci)
            if t<start or name=="iql":
                np.testing.assert_allclose(obs,d["observations"][t],atol=1e-4,rtol=0,err_msg=f"IQL observation at {t}")
                np.testing.assert_allclose(proposed,d["actions"][t],atol=1e-5,rtol=0,err_msg=f"IQL checkpoint at {t}")
                action=d["actions"][t].copy()
            else:
                # Completed state only: same clean simulator-state access for all guardrails.
                state=measure(env,int(env.buildings[0].time_step)-1)
                np.testing.assert_allclose(prev,state["temp"],atol=1e-4,rtol=0)
                if name in ("basic_rbc","reactive_rbc","proactive_rbc","bounded_proactive_rbc"):
                    rb=np.clip(np.asarray(rbc.predict([obs.tolist()],deterministic=True),dtype=np.float32).reshape(-1),lo,hi)
                    if rb.shape!=proposed.shape: raise ValueError("RBC action shape mismatch")
                    if name=="basic_rbc":
                        action=rb.copy(); reasons=["rbc"]*len(ci)
                    else:
                        for b,k in enumerate(ci):
                            if state["occupied"][b] and prev[b]>state["upper"][b]-(0. if name=="reactive_rbc" else .5):
                                action[k]=bounded(proposed[k],rb[k],lo[k],hi[k],cap,.05) if name=="bounded_proactive_rbc" else rb[k]
                                reasons[b]="rbc_guard"
                else:
                    for b,k in enumerate(ci):
                        if not state["occupied"][b]: continue
                        base=float(proposed[k]); lower=float(state["lower"][b]); upper=float(state["upper"][b]); temp=float(prev[b])
                        if name in ("fixed_step","proportional"):
                            # Symmetric comfort-band heuristic, matched local action budget.
                            err=(temp-(upper-.5)) if temp>upper-.5 else (temp-(lower+.5)) if temp<lower+.5 else 0.
                            adj=np.sign(err)*.05 if name=="fixed_step" else np.clip(.025*err,-.05,.05)
                            action[k]=bounded(base,base+adj,lo[k],hi[k],cap,.05)
                            reasons[b]=name
                        else:
                            baseline=temp
                            if name.startswith("factual"):
                                # Same five features as fit_factual, using only current and past data.
                                x=np.array([[temp,temp-float(prevprev[b]),base,float(prevact[k]),float(obs[ti[b]])]])
                                baseline+=float(factual[b].predict(x)[0])
                            slope=pooled if name=="factual_pooled" else float(slopes[b])
                            margin=0.
                            if name.endswith("_margin"):
                                label="IQLFactualPlusLocalDelta" if name.startswith("factual") else "PersistencePlusLocalDelta"
                                margin=float(cfg["calibration_max_abs_error_c"][f"{label}:B{b+1}"])
                            action[k],reasons[b]=choose_predictive(base,baseline,slope,lower,upper,float(lo[k]),float(hi[k]),cap,margin)
                            pred[b]=baseline+slope*(float(action[k])-base)
                if name!="basic_rbc" and not np.array_equal(action[others],proposed[others]):
                    raise AssertionError("Noncooling action changed")
            row,nextobs=take_step(env,obs,action,episode=0,step=t,last_completed_temperature=prev)
            if t<start or name=="iql":
                for key in ("post_action_temperature_c","post_action_net_electricity","post_action_cooling_demand"):
                    np.testing.assert_allclose(row[key],d[key][t],atol=1e-4,rtol=0,err_msg=f"IQL replay {key} at {t}")
            if t>=start:
                m=measure(env,row["simulator_time_step"])
                for b,k in enumerate(ci):
                    rows.append(dict(controller=name,step=t,building=b+1,
                        occupied=bool(m["occupied"][b]),temperature_c=float(m["temp"][b]),
                        lower_c=float(m["lower"][b]),upper_c=float(m["upper"][b]),
                        violation_c=violation(m["temp"][b],m["lower"][b],m["upper"][b]),
                        baseline_cooling=float(proposed[k]),applied_cooling=float(action[k]),
                        cooling_changed=bool(abs(action[k]-proposed[k])>1e-6),
                        noncooling_changed=bool(np.any(abs(action[others]-proposed[others])>1e-6)),
                        predicted_temperature_c=pred[b],reason=reasons[b],
                        net_kwh=float(m["net"][b]),cooling_kwh=float(m["cooling"][b]),
                        cost=float(m["cost"][b]),carbon=float(m["carbon"][b])))
            prevprev,prev,prevact=prev,row["post_action_temperature_c"].copy(),action.copy()
            obs=nextobs
            if row["terminal"] and t+1<stop: raise ValueError("Early termination")
        if len(rows)!=(stop-start)*len(ci): raise AssertionError("Missing rows")
        return rows
    finally: env.close()

def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    from evaluate_citylearn_iql_local_response import fit_factual, FIT
    from evaluate_citylearn_iql_counterfactual_transfer import load
    from evaluate_citylearn_models import load_dataset,build_and_load_algo
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schema",type=Path,default=ROOT/"external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json")
    p.add_argument("--iql-data",type=Path,default=ROOT/"data/citylearn_iql_action_outcomes_v1.npz")
    p.add_argument("--data",type=Path,default=ROOT/"data/citylearn_logged_multi.npz")
    p.add_argument("--model",type=Path,default=ROOT/"results/trust_ensemble/citylearn_iql_seed_0.d3")
    p.add_argument("--config",type=Path,default=ROOT/"results/citylearn_iql_local_response_v1_config.json")
    p.add_argument("--out-prefix",type=Path,required=True)
    p.add_argument("--start",type=int,default=504);p.add_argument("--stop",type=int,default=719)
    p.add_argument("--controllers",nargs="+",choices=CONTROLLERS,default=list(CONTROLLERS))
    args=p.parse_args()
    d=load(args.iql_data); cfg=json.loads(args.config.read_text())
    if tuple(cfg["fit_block"])!=FIT or not 504<=args.start<args.stop<=min(719,len(d["actions"])):
        p.error("Require original fit block and evaluation within [504,719)")
    if len(set(args.controllers))!=len(args.controllers): p.error("Duplicate controllers")
    if cfg.get("offsets")!=[-.05,.05] or len(cfg["local_slopes"])!=3: p.error("Unexpected calibration config")
    if Path(cfg["schema"]).resolve()!=args.schema.resolve() or Path(cfg["iql_data"]).resolve()!=args.iql_data.resolve():
        p.error("Use the same nominal schema and logged trajectory as calibration")
    paths={k:Path(str(args.out_prefix)+"_"+k+ext) for k,ext in (("trace",".csv"),("summary",".csv"),("config",".json"))}
    if any(x.exists() for x in paths.values()): p.error("Refusing to overwrite")
    factual=fit_factual(d); slopes=cfg["local_slopes"]
    dataset,observations,actions=load_dataset(str(args.data))
    policy=build_and_load_algo("iql",str(args.model),dataset,observations,actions)
    rows=[]; reports=[]
    for name in args.controllers:
        print(f"Running {name}: prefix replay then {args.start}:{args.stop}",flush=True)
        r=rollout(args,name,args.start,args.stop,d,policy,factual,slopes,cfg); rows.extend(r)
        s=summarize(r,name,args.start,args.stop); reports.append(s); print(s,flush=True)
    args.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    write_csv(paths["trace"],rows);write_csv(paths["summary"],reports)
    with paths["config"].open("x") as f:
        json.dump(dict(start=args.start,stop=args.stop,controllers=args.controllers,model=str(args.model),
                       source_config=str(args.config),slopes=slopes,
                       limitations="Nominal development-only closed loop, shared IQL prefix, completed-state oracle-assisted guardrails; previous occupancy and bounds used for selection, actual current labels for evaluation. Local candidates within +/-0.05 and training cap. Cooling action used as energy proxy; no guarantee after closed-loop shift. Heuristic settings fixed, not tuned. BasicRBC uses all actions; other variants preserve IQL noncooling actions."),f,indent=2)
    print("Saved:",paths)
if __name__=="__main__": main()
