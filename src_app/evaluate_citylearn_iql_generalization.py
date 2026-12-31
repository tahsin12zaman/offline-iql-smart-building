#!/usr/bin/env python3
"""Frozen model recipe transfer to factual IQL trajectory; no simulator needed."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def load(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    s = d['step']; n = len(s)
    o = d['observations']; p = d['previous_completed_temperature_c']; y = d['post_action_temperature_c']
    a = d['actions'][:, d['cooling_action_indices']]
    b = o[:, d['indoor_observation_indices']]
    if o.shape != (n,52) or any(x.shape != (n,3) for x in (p,y,a,b)):
        raise ValueError('Unexpected dimensions')
    for x in (o,p,y,a,b):
        if not np.isfinite(x[s>=12]).all():
            raise ValueError('Nonfinite values after warmup')
    return d, y, {'B0':b,'B1':p,'M3':o,'M4':np.column_stack((o,a)), 'M5':np.column_stack((o,p)), 'M6':np.column_stack((o,p,a))}


def evaluate(train_path, iql_path, out):
    if out.exists(): raise FileExistsError(out)
    d,y,x = load(train_path)
    q,z,v = load(iql_path)
    for k in ('cooling_action_indices','indoor_observation_indices'):
        if not np.array_equal(d[k],q[k]): raise ValueError(f'Index mismatch: {k}')
    if len(y)!=1200 or len(np.unique(d['episode_ids']))!=6 or any(not np.array_equal(np.sort(d['step'][d['episode_ids']==e]),np.arange(200)) for e in np.unique(d['episode_ids'])): raise ValueError('Unexpected training dataset coverage')
    if len(z)!=719 or len(np.unique(q['episode_ids']))!=1 or not np.array_equal(q['step'],np.arange(719)): raise ValueError('Expected one complete IQL trajectory')
    train=(d['step']>=12)&(d['step']<120)
    pred={'B0':v['B0'],'B1':v['B1']}
    valid=q['step']>=12
    for name in ('M3','M4','M5','M6'):
        model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,random_state=126,n_jobs=1)
        model.fit(x[name][train],y[train])
        pred[name]=np.full(z.shape,np.nan)
        pred[name][valid]=model.predict(v[name][valid])
    rows=[]
    print('IQL GENERALIZATION: factual prediction, no fitting on IQL data')
    print('Training rows:',train.sum())
    for label,mask in [('overlapping_train_clock',valid&(q['step']<120)),('later_clock',q['step']>=120),('beyond_collection',q['step']>=200)]:
        print('\n',label,'rows=',mask.sum())
        print('Model    MAE    RMSE   P95abs  P95under P95over   B1 MAE  B2 MAE  B3 MAE')
        for name,p in pred.items():
            err=p[mask]-z[mask]
            for b in range(4):
                e=err.ravel() if b==0 else err[:,b-1]
                rows.append(dict(split=label,model=name,building='all' if b==0 else str(b),n=len(e),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),p95_abs=float(np.percentile(abs(e),95)),p95_under=float(np.percentile(np.maximum(-e,0),95)),p95_over=float(np.percentile(np.maximum(e,0),95)),bias=float(np.mean(e))))
            r=rows[-4]; print(f"{name:5s} {r['mae']:7.3f} {r['rmse']:7.3f} {r['p95_abs']:7.3f} {r['p95_under']:8.3f} {r['p95_over']:7.3f} "+' '.join(f"{j['mae']:7.3f}" for j in rows[-3:]))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('\nSaved:',out)
    print('Same scenario; overlapping clock results are not temporal holdout. Later partitions overlap. No causal or safety guarantee.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-data',type=Path,default=Path('data/citylearn_action_outcomes_v1_validation.npz'))
    p.add_argument('--iql-data',type=Path,default=Path('data/citylearn_iql_action_outcomes_v1.npz'))
    p.add_argument('--out',type=Path,default=Path('results/citylearn_iql_generalization_v1.csv'))
    a=p.parse_args();evaluate(a.train_data,a.iql_data,a.out)
