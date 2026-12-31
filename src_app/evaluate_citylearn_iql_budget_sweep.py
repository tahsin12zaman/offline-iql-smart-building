#!/usr/bin/env python3
"""Nominal development diagnostic: intervention authority without learned prediction.
Reuses previously verified closed-loop measurement and replay interfaces.
No predictor is evaluated outside its validated +/-0.05 range.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from evaluate_citylearn_iql_recovery_closedloop import ROOT, measure, summarize, violation, write_csv

def adjust(base, target, lo, hi, cap, budget):
    ceiling = min(hi, cap)
    if base > ceiling + 1e-7:
        return float(base)
    return float(np.clip(target, max(lo, base-budget), min(ceiling, base+budget)))

def rollout(args, method, budget, d, policy, cfg, name):
    from citylearn.citylearn import CityLearnEnv
    from citylearn.agents.rbc import BasicRBC
    from collect_citylearn_action_outcomes import flatten, take_step, cooling_indices
    env = CityLearnEnv(str(args.schema.resolve()), central_agent=True)
    rows = []
    prev = None
    try:
        ci = np.asarray(cooling_indices(env))
        if not np.array_equal(ci, d["cooling_action_indices"]):
            raise ValueError("Action mapping mismatch")
        lo, hi = map(lambda x: np.asarray(x, dtype=np.float32),
                     (env.action_space[0].low, env.action_space[0].high))
        others = np.setdiff1d(np.arange(len(lo)), ci)
        rbc = BasicRBC(env)
        obs = flatten(env.reset(seed=cfg["seed"]))
        for t in range(args.stop):
            proposed = np.clip(np.asarray(policy.predict(obs.reshape(1,-1))[0],
                                          dtype=np.float32), lo, hi)
            if proposed.shape != lo.shape or not np.isfinite(proposed).all():
                raise ValueError("Invalid IQL action")
            action = proposed.copy()
            reason = ["iql"] * len(ci)
            if t < args.start:
                np.testing.assert_allclose(obs,d["observations"][t],atol=1e-4,rtol=0)
                np.testing.assert_allclose(proposed,d["actions"][t],atol=1e-5,rtol=0)
                action = d["actions"][t].copy()
            else:
                state = measure(env, int(env.buildings[0].time_step)-1)
                np.testing.assert_allclose(prev,state["temp"],atol=1e-4,rtol=0)
                if method == "bounded_proactive_rbc":
                    rb = np.clip(np.asarray(rbc.predict([obs.tolist()],deterministic=True),
                                            dtype=np.float32).reshape(-1),lo,hi)
                    if rb.shape != proposed.shape:
                        raise ValueError("RBC action shape mismatch")
                for b,k in enumerate(ci):
                    if not state["occupied"][b]:
                        continue
                    base = float(proposed[k])
                    temp, lower, upper = (float(state[x][b]) for x in ("temp","lower","upper"))
                    err = temp-(upper-.5) if temp>upper-.5 else temp-(lower+.5) if temp<lower+.5 else 0.
                    if method == "bounded_proactive_rbc":
                        if temp <= upper-.5:
                            continue
                        target = float(rb[k])
                    elif method == "fixed_step":
                        target = base + float(np.sign(err))*budget
                    elif method == "proportional":
                        target = base + float(np.clip(.025*err,-budget,budget))
                    else:
                        raise ValueError(method)
                    action[k] = adjust(base,target,float(lo[k]),float(hi[k]),args.cap,budget)
                    reason[b] = method
                if not np.array_equal(action[others],proposed[others]):
                    raise AssertionError("Noncooling action changed")
                if np.any(abs(action[ci]-proposed[ci]) > budget+1e-6):
                    raise AssertionError("Exceeded action budget")
            row, nextobs = take_step(env,obs,action,episode=0,step=t,
                                     last_completed_temperature=prev)
            if t < args.start:
                for key in ("post_action_temperature_c","post_action_net_electricity","post_action_cooling_demand"):
                    np.testing.assert_allclose(row[key],d[key][t],atol=1e-4,rtol=0)
            if t >= args.start:
                m = measure(env,row["simulator_time_step"])
                for b,k in enumerate(ci):
                    delta = float(action[k]-proposed[k])
                    rows.append(dict(controller=name,method=method,budget=budget,cap=args.cap,
                        step=t,building=b+1,occupied=bool(m["occupied"][b]),
                        temperature_c=float(m["temp"][b]),lower_c=float(m["lower"][b]),
                        upper_c=float(m["upper"][b]),violation_c=violation(m["temp"][b],m["lower"][b],m["upper"][b]),
                        baseline_cooling=float(proposed[k]),applied_cooling=float(action[k]),
                        action_delta=delta,positive_budget_hit=bool(np.isclose(delta,budget,atol=1e-6,rtol=0)),
                        negative_budget_hit=bool(np.isclose(delta,-budget,atol=1e-6,rtol=0)),
                        cap_hit=bool(np.isclose(action[k],min(hi[k],args.cap),atol=1e-6,rtol=0)),
                        base_above_cap=bool(proposed[k]>min(hi[k],args.cap)+1e-7),
                        cooling_changed=bool(abs(delta)>1e-6),noncooling_changed=False,
                        reason=reason[b],net_kwh=float(m["net"][b]),cooling_kwh=float(m["cooling"][b]),
                        cost=float(m["cost"][b]),carbon=float(m["carbon"][b])))
            prev = row["post_action_temperature_c"].copy()
            obs = nextobs
            if row["terminal"] and t+1<args.stop:
                raise ValueError("Early termination")
        if len(rows) != (args.stop-args.start)*len(ci):
            raise AssertionError("Missing rows")
        return rows
    finally:
        env.close()

def report(rows,name,args,method,budget):
    s=summarize(rows,name,args.start,args.stop)
    s.update(method=method,budget=budget,cap=args.cap)
    for b in range(1,4):
        occ=[r for r in rows if r["building"]==b and r["occupied"]]
        for key in ("positive_budget_hit","negative_budget_hit","cap_hit","base_above_cap"):
            s[f"B{b}_{key}_pct"]=100*float(np.mean([r[key] for r in occ])) if occ else None
    occ=[r for r in rows if r["occupied"]]
    s["all_occupied_discomfort_pct"]=100*float(np.mean([r["violation_c"]>0 for r in occ])) if occ else None
    s["all_occupied_mean_violation_c"]=float(np.mean([r["violation_c"] for r in occ])) if occ else None
    return s

def main():
    from evaluate_citylearn_iql_counterfactual_transfer import load
    from evaluate_citylearn_models import load_dataset,build_and_load_algo
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schema",type=Path,default=ROOT/"external/CityLearn/data/datasets/citylearn_challenge_2023_phase_2_local_evaluation/schema.json")
    p.add_argument("--iql-data",type=Path,default=ROOT/"data/citylearn_iql_action_outcomes_v1.npz")
    p.add_argument("--data",type=Path,default=ROOT/"data/citylearn_logged_multi.npz")
    p.add_argument("--model",type=Path,default=ROOT/"results/trust_ensemble/citylearn_iql_seed_0.d3")
    p.add_argument("--config",type=Path,default=ROOT/"results/citylearn_iql_local_response_v1_config.json")
    p.add_argument("--out-prefix",type=Path,required=True)
    p.add_argument("--start",type=int,default=504); p.add_argument("--stop",type=int,default=719)
    p.add_argument("--budgets",type=float,nargs="+",default=[.025,.05,.075,.10,.15,.20])
    p.add_argument("--methods",nargs="+",choices=["bounded_proactive_rbc","fixed_step","proportional"],default=["bounded_proactive_rbc","fixed_step","proportional"])
    p.add_argument("--cap",type=float,default=None)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text()); d=load(args.iql_data)
    if not 504<=args.start<args.stop<=min(719,len(d["actions"])):
        p.error("Require development window within [504,719)")
    if args.cap is None: args.cap=float(cfg["training_cap"])
    if not np.isfinite(args.cap) or args.cap<=0 or args.cap>1:
        p.error("Invalid cap")
    if any(not np.isfinite(x) or not 0<x<=1 for x in args.budgets) or len(set(args.budgets))!=len(args.budgets) or len(set(args.methods))!=len(args.methods):
        p.error("Require distinct positive budgets and methods")
    if Path(cfg["schema"]).resolve()!=args.schema.resolve() or Path(cfg["iql_data"]).resolve()!=args.iql_data.resolve():
        p.error("Use original nominal schema and IQL trajectory")
    paths={k:Path(str(args.out_prefix)+"_"+k+ext) for k,ext in (("trace",".csv"),("summary",".csv"),("config",".json"))}
    if any(x.exists() for x in paths.values()): p.error("Refusing to overwrite outputs")
    dataset,observations,actions=load_dataset(str(args.data))
    policy=build_and_load_algo("iql",str(args.model),dataset,observations,actions)
    rows=[]; reports=[]
    for method in args.methods:
        for budget in args.budgets:
            name=f"{method}_{budget:.6g}"
            print(f"Running {name}",flush=True)
            r=rollout(args,method,budget,d,policy,cfg,name); rows.extend(r)
            s=report(r,name,args,method,budget); reports.append(s)
            print({k:s[k] for k in ("controller","net_kwh","worst_discomfort_pct","worst_mean_violation_c","B1_positive_budget_hit_pct","B1_cap_hit_pct")},flush=True)
    args.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    write_csv(paths["trace"],rows); write_csv(paths["summary"],reports)
    with paths["config"].open("x") as fp:
        json.dump(dict(start=args.start,stop=args.stop,budgets=args.budgets,methods=args.methods,cap=args.cap,model=str(args.model),source_config=str(args.config),limitations="Repeated nominal development window, one IQL seed, fixed heuristic parameters, completed simulator state, no learned predictor or safety guarantee. Cap and budget are separate bounds. No final-test claim."),fp,indent=2)
    print("Saved:",paths)

if __name__=="__main__":
    main()
