#!/usr/bin/env python3
"""Matched one-step cooling counterfactuals on held-out logged histories."""
import argparse
from pathlib import Path
import csv
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from collect_citylearn_action_outcomes import SCHEMA, flatten, take_step, cooling_indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/citylearn_action_outcomes_v1_validation.npz'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--schema', type=Path, default=SCHEMA)
    p.add_argument('--seed', type=int, default=126)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.data, allow_pickle=False) as f:
        d = {k:f[k] for k in f.files}
    s, ep = d['step'], d['episode_ids']
    obs, prev, y, acts = (d[k] for k in ('observations','previous_completed_temperature_c','post_action_temperature_c','actions'))
    ci = d['cooling_action_indices']
    train = (s >= 12) & (s < 120)
    models = {}
    for name, feedback in [('M4',False),('M6',True)]:
        x = np.column_stack((obs,prev,acts[:,ci])) if feedback else np.column_stack((obs,acts[:,ci]))
        models[name] = ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,random_state=126,n_jobs=1).fit(x[train],y[train])
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(str(args.schema.resolve()),central_agent=True)
    rows = []
    tol = 1e-4
    def check(a,b,label):
        np.testing.assert_allclose(a,b,rtol=0,atol=tol,err_msg=label)
    try:
        if not np.array_equal(cooling_indices(env),ci):
            raise ValueError('Cooling index mismatch')
        low, high = env.action_space[0].low, env.action_space[0].high
        doses = np.unique(acts[train][:,ci])
        def replay(history, candidate):
            ob = flatten(env.reset(seed=args.seed)); last = None
            for j, ix in enumerate(history):
                check(ob,obs[ix],'Replay observation mismatch')
                if j:
                    check(last,prev[ix],'Replay previous temperature mismatch')
                final = j == len(history)-1
                action = candidate if final else acts[ix]
                if np.any(action < low-1e-6) or np.any(action > high+1e-6):
                    raise ValueError('Candidate outside action bounds')
                r, ob = take_step(env,ob,action,episode=int(ep[ix]),step=int(s[ix]),last_completed_temperature=last)
                if r['simulator_time_step'] != d['simulator_time_step'][ix]:
                    raise ValueError('Simulator time mismatch')
                last = r['post_action_temperature_c']
                if not final or np.array_equal(candidate,acts[ix]):
                    check(last,y[ix],'Replay completed temperature mismatch')
                    check(r['post_action_net_electricity'],d['post_action_net_electricity'][ix],'Replay electricity mismatch')
                if r['terminal'] and not final:
                    raise RuntimeError('Premature termination')
            return last.copy(),r['post_action_net_electricity'].copy()
        def predict(ix,action):
            return {n:m.predict(np.r_[obs[ix],prev[ix],action[ci]][None,:] if n=='M6' else np.r_[obs[ix],action[ci]][None,:])[0] for n,m in models.items()}
        for e in np.unique(ep)[:2]:
            for t in (160,184):
                history = np.flatnonzero((ep==e)&(s<=t)); history=history[np.argsort(s[history])]
                if not np.array_equal(s[history],np.arange(t+1)):
                    raise ValueError('Missing history')
                ix = history[-1]; factual = acts[ix].copy()
                base, energy = replay(history,factual)
                placebo, pe = replay(history,factual)
                check(placebo,base,'Placebo temperature mismatch'); check(pe,energy,'Placebo energy mismatch')
                bp = predict(ix,factual)
                print(f'Episode {e}, step {t}: replay and placebo passed',flush=True)
                for b,k in enumerate(ci):
                    for dose in doses:
                        a = factual.copy(); a[k]=dose
                        if np.array_equal(a,factual): continue
                        actual, en = replay(history,a)
                        pred = predict(ix,a)
                        for name in models:
                            rows.append(dict(episode=int(e),step=t,building=b+1,model=name,baseline_action=float(factual[k]),candidate_action=float(dose),actual_temperature=float(actual[b]),predicted_temperature=float(pred[name][b]),actual_delta=float(actual[b]-base[b]),predicted_delta=float(pred[name][b]-bp[name][b]),energy_delta=float(en[b]-energy[b])))
    finally:
        env.close()
    print('\nCOUNTERFACTUAL MODEL VALIDATION (same weather, logged histories)')
    for name in models:
        r=[v for v in rows if v['model']==name]
        actual=np.array([v['actual_delta'] for v in r]); pred=np.array([v['predicted_delta'] for v in r]); err=pred-actual
        meaningful=np.abs(actual)>0.1
        print(f'{name}: n={len(r)} absolute temperature MAE={np.mean([abs(v["predicted_temperature"]-v["actual_temperature"]) for v in r]):.3f} C; delta MAE={np.mean(abs(err)):.3f} C; zero-effect baseline MAE={np.mean(abs(actual)):.3f} C; delta P95 error={np.percentile(abs(err),95):.3f} C; direction agreement (>0.1 C)={np.mean(np.sign(pred[meaningful])==np.sign(actual[meaningful])) if meaningful.any() else float("nan"):.3f}')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('Saved:',args.out)

if __name__=='__main__':
    main()
