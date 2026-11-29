"""Tests for factual, within-rollout multi-horizon overheating labels and splits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_app'))
import analyze_citylearn_multihorizon_action_risk as multi


def example(steps=80, conditions=('Original', '+1C'), seeds=(0, 1)):
    records = []
    rng = np.random.default_rng(85)
    for condition in conditions:
        for seed in seeds:
            for b in (1, 2, 3):
                for t in range(steps):
                    gap = float(rng.uniform(.05, 1.1))
                    action = float(rng.normal(.1, .08))
                    risk = 1 / (1 + np.exp(6 * (gap-.45) + 2*action))
                    records.append(dict(
                        controller='iql', policy_seed=seed,
                        scenario_condition=condition, step=t, building=b,
                        decision_occupied=1, decision_combined_violation=0,
                        decision_distance_to_upper_c=gap,
                        decision_indoor_temperature=26-gap,
                        decision_cooling_setpoint=25.5, decision_comfort_band=.5,
                        proposed_cooling_action=action, executed_cooling_action=action,
                        outcome_next_completed_available=1,
                        outcome_next_overheated=int(rng.random() < risk),
                        decision_intervened=0,
                    ))
    return pd.DataFrame(records)


def test_future_horizon_any_event_does_not_cross_traj_or_terminal():
    f=example(steps=5,conditions=('Original',),seeds=(0,))
    f['outcome_next_overheated']=0
    f.loc[(f.building==1)&(f.step==2),'outcome_next_overheated']=1
    labeled=multi.construct_horizon_labels(f,3)
    b=labeled[labeled.building==1].set_index('step')
    assert b.loc[0,'label_h3']==1  # t=0 -> post states at t=0,1,2
    assert b.loc[1,'label_h3']==1  # t=1 -> includes t=2
    assert b.loc[2,'label_h3']==1
    assert b.loc[3,'complete_h3']==False
    assert np.isnan(b.loc[3,'label_h3'])
    assert np.isnan(b.loc[4,'label_h3'])
    other=labeled[labeled.building==2].set_index('step')
    assert other.loc[0,'label_h3']==0  # not borrowing other building's event


def test_gap_in_steps_does_not_make_fake_future():
    f=example(steps=6,conditions=('Original',),seeds=(0,))
    f=f.loc[~((f.building==1)&(f.step==3))]
    labeled=multi.construct_horizon_labels(f,3)
    b=labeled[labeled.building==1].set_index('step')
    assert np.isnan(b.loc[1,'label_h3'])  # steps 1,2,4: not contiguous
    assert np.isnan(b.loc[2,'label_h3'])
    assert labeled.loc[(labeled.building==2)&(labeled.step==1), 'complete_h3'].all()


def test_missing_future_label_is_censored_not_zero():
    f=example(steps=5,conditions=('Original',),seeds=(0,))
    f.loc[(f.building==1)&(f.step==1), 'outcome_next_completed_available']=0
    f.loc[(f.building==1)&(f.step==1), 'outcome_next_overheated']=np.nan
    labeled=multi.construct_horizon_labels(f,3)
    assert labeled.loc[(labeled.building==1)&(labeled.step==0), 'label_h3'].isna().all()
    assert labeled.loc[(labeled.building==1)&(labeled.step==2), 'label_h3'].notna().all()


def test_currently_occupied_comfortable_filter_applied_after_horizon():
    f=example(steps=5,conditions=('Original',),seeds=(0,))
    f.loc[(f.building==1)&(f.step==1), 'decision_combined_violation']=1
    f.loc[(f.building==1)&(f.step==2), 'outcome_next_overheated']=1
    labeled=multi.construct_horizon_labels(f,3)
    rows=multi.eligible_horizon_rows(labeled,3)
    assert ((rows.building==1)&(rows.step==0)).any()
    assert not ((rows.building==1)&(rows.step==1)).any()
    assert rows.loc[(rows.building==1)&(rows.step==0),'label_h3'].iloc[0]==1


def test_train_boundary_prevents_future_label_leakage():
    f=example(steps=80)
    support, perf, delta=multi.fit_compare(f, horizons=(1,4,8),train_end=50)
    assert support.set_index('horizon').loc[1,'train_last_label_step'] <= 49
    assert support.set_index('horizon').loc[4,'train_last_label_step'] <= 49
    assert support.set_index('horizon').loc[8,'train_last_label_step'] <= 49
    assert set(delta.horizon)=={1,4,8}
    assert set(perf.model)==set(multi.VALID_MODELS)
    assert len(perf)==3*2*3
    assert all(delta.rows>0)


def test_only_executed_iql_actions_eligible(tmp_path):
    f=example(steps=9)
    f.loc[0,'executed_cooling_action']=123
    file=tmp_path/'records.csv'
    f.to_csv(file,index=False)
    with pytest.raises(ValueError, match='not executed'):
        multi.load_factual_iql(file)


def test_duplicate_key_rejected(tmp_path):
    f=example(steps=9)
    f=pd.concat([f,f.iloc[[0]]])
    file=tmp_path/'records.csv'
    f.to_csv(file,index=False)
    with pytest.raises(ValueError, match='Repeated'):
        multi.load_factual_iql(file)


def test_later_observation_does_not_enter_model_features():
    f=example(steps=9)
    f['post_indoor_temperature']=999999
    s=multi.make_features(f, False)
    a=multi.make_features(f, True)
    assert a.shape[1]==s.shape[1]+1
    assert np.max(np.abs(a)) < 999999


def test_horizon_one_equals_factual_next_step_label():
    f=example(steps=9)
    lab=multi.construct_horizon_labels(f,1)
    np.testing.assert_array_equal(lab['label_h1'],lab['outcome_next_overheated'])
