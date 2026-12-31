#!/usr/bin/env python3
"""Chronological, same-weather thermal prediction feasibility; no simulator needed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(path, out):
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    s, ep = d['step'], d['episode_ids']
    obs, prev, y = (d[k] for k in ('observations', 'previous_completed_temperature_c', 'post_action_temperature_c'))
    a = d['actions'][:, d['cooling_action_indices']]
    nominal = obs[:, d['indoor_observation_indices']]
    if len(s) != 1200 or len(np.unique(ep)) != 6 or any(not np.array_equal(np.sort(s[ep == e]), np.arange(200)) for e in np.unique(ep)):
        raise ValueError('Expected six complete 200-step episodes')
    if obs.shape != (1200, 52) or y.shape != (1200, 3) or a.shape != (1200, 3) or prev.shape != y.shape:
        raise ValueError('Unexpected data dimensions')
    train = (s >= 12) & (s < 120)
    splits = {'validation': (s >= 120) & (s < 160), 'test': (s >= 160) & (s < 200)}
    for x in (obs, prev, y, a, nominal):
        if not np.isfinite(x[s >= 12]).all():
            raise ValueError('Nonfinite data after warmup')
    def ridge():
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    def trees():
        return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, random_state=126, n_jobs=1)
    oa = np.column_stack((obs, a))
    op = np.column_stack((obs, prev))
    opa = np.column_stack((obs, prev, a))
    specs = {'M1': (ridge(), obs), 'M2': (ridge(), oa), 'M3': (trees(), obs), 'M4': (trees(), oa), 'M5': (trees(), op), 'M6': (trees(), opa)}
    predictions = {'B0': nominal, 'B1': prev}
    for name, (model, x) in specs.items():
        model.fit(x[train], y[train])
        pred = np.full(y.shape, np.nan, dtype=float)
        for mask in splits.values():
            pred[mask] = model.predict(x[mask])
        predictions[name] = pred
    rows = []
    for split, mask in splits.items():
        for name, pred in predictions.items():
            err = pred[mask] - y[mask]
            for b in range(4):
                e = err.ravel() if b == 0 else err[:, b-1]
                rows.append(dict(split=split, model=name, building='all' if b == 0 else str(b), mae=float(np.mean(abs(e))), rmse=float(np.sqrt(np.mean(e**2))), p95_abs=float(np.percentile(abs(e),95)), max_abs=float(np.max(abs(e))), bias=float(np.mean(e)), p95_underprediction=float(np.percentile(np.maximum(-e,0),95))))
    print('ACTION-OUTCOME MODEL FEASIBILITY REPORT')
    print('Train:', train.sum(), 'Validation:', splits['validation'].sum(), 'Test:', splits['test'].sum())
    print('Same weather; no independent-weather or counterfactual validation.')
    for split in splits:
        print('\n'+split.upper())
        print('Model      MAE     RMSE   P95abs   MaxAbs  P95under')
        r = {v['model']:v for v in rows if v['split']==split and v['building']=='all'}
        for n,v in r.items():
            print(f"{n:5s} {v['mae']:8.3f} {v['rmse']:8.3f} {v['p95_abs']:8.3f} {v['max_abs']:8.3f} {v['p95_underprediction']:8.3f}")
        for base, aug in [('M1','M2'),('M3','M4'),('M5','M6'),('M3','M5'),('M4','M6')]:
            old,new = r[base]['mae'],r[aug]['mae']
            print(f'{base}->{aug}: MAE reduction {old-new:+.4f} C ({100*(old-new)/old:+.2f}%)' if old else f'{base}->{aug}: MAE reduction {old-new:+.4f} C')
        print('Per-building MAE:')
        for n in predictions:
            print(n, ' '.join(f"{v['mae']:.4f}" for v in rows if v['split']==split and v['model']==n and v['building']!='all'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\nSaved:', out)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/citylearn_action_outcomes_v1_validation.npz'))
    p.add_argument('--out', type=Path, default=Path('results/citylearn_action_outcome_feasibility_v1.csv'))
    args=p.parse_args(); evaluate(args.data,args.out)
