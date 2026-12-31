"""Unit tests for action-responsive dynamics preflight. Simulator integration runs locally."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src_app' if (root/'src_app').is_dir() else Path(__file__).resolve().parent))
from diagnose_citylearn_cooling_action_effect import (
    extract_indices, completed_value, read_offline_action_support,
    evaluate_single_trial, paired_effect,
)


def make_trial(perturb=0., before=(23., 24., 25.), n=4):
    rows=[]
    for t in range(1, n+1):
        for b in range(1,4):
            rows.append(dict(after_steps=t, building_index=b,
                             indoor_c=before[b-1]- (perturb if b == 2 else 0.),
                             net_electricity=2. + (perturb if b == 2 else 0.),
                             cooling_demand=1. + (perturb if b == 2 else 0.)))
    return pd.DataFrame(rows)


def test_action_indices_by_name():
    assert extract_indices(['dhw_storage','cooling_device','cooling_device','cooling_device'],3) == [1,2,3]
    with pytest.raises(ValueError):
        extract_indices(['cooling_device'],3)


def test_effect_attributable_only_with_identical_prestate_and_placebo():
    base=make_trial()
    treated=make_trial(.4)
    summary, detail=paired_effect(base,treated,base,building_index=2,pulse_step=48,
                                  high_value=1.,pre_base=np.array([23.,24.,25.]),
                                  pre_treatment=np.array([23.,24.,25.]),
                                  pre_placebo=np.array([23.,24.,25.]))
    assert np.isclose(summary['delta_temp_first_completed_c'],-.4)
    assert np.isclose(summary['sum_net_electricity_effect'],1.6)
    assert summary['action_effect_detectable'] is True
    assert np.isclose(detail.loc[detail.building_index.eq(1), 'delta_indoor_c'].abs().sum(), 0.)


def test_detect_nondeterministic_placebo():
    with pytest.raises(RuntimeError, match='placebo'):
        paired_effect(make_trial(), make_trial(.2), make_trial(.1),
                      building_index=2,pulse_step=48,high_value=1.,
                      pre_base=np.array([23.,24.,25.]),
                      pre_treatment=np.array([23.,24.,25.]),
                      pre_placebo=np.array([23.,24.,25.]))


def test_detect_prestate_mismatch():
    with pytest.raises(RuntimeError, match='Pre-pulse'):
        paired_effect(make_trial(), make_trial(.2), make_trial(),
                      building_index=2,pulse_step=48,high_value=1.,
                      pre_base=np.array([23.,24.,25.]),
                      pre_treatment=np.array([23.,24.1,25.]),
                      pre_placebo=np.array([23.,24.,25.]))


def test_duplicate_rows_rejected():
    f=make_trial()
    with pytest.raises(ValueError, match='Duplicate'):
        paired_effect(pd.concat([f,f.iloc[[0]]]), f, f,
                      building_index=2,pulse_step=48,high_value=1.,
                      pre_base=np.array([23.,24.,25.]),
                      pre_treatment=np.array([23.,24.,25.]),
                      pre_placebo=np.array([23.,24.,25.]))


def test_offline_support_detects_fixed_temps_despite_varied_actions(tmp_path):
    ids=np.repeat(np.arange(3),5)
    obs=np.tile(np.arange(5,dtype='float32')[:,None],(3,2,1)).reshape(15,2)
    actions=np.zeros((15,3),dtype='float32')
    for e in range(3):
        actions[e*5:(e+1)*5,1]=e*.25
    p=tmp_path/'toy.npz'
    np.savez(p,observations=obs,actions=actions,episode_ids=ids)
    info=read_offline_action_support(p,[1],[0])
    assert info['max_between_episode_indoor_temp_std_c']==0.
    assert info['mean_between_episode_cooling_action_std']>0.
    assert info['fraction_time_building_cells_varying_cooling_action']==1.


class FakeBuilding:
    def __init__(self):
        self.time_step=0
        self.indoor_dry_bulb_temperature=np.zeros(50,dtype=float)
        self.net_electricity_consumption=np.zeros(50,dtype=float)
        self.cooling_demand=np.zeros(50,dtype=float)

class FakeEnv:
    def __init__(self):
        self.buildings=[FakeBuilding(),FakeBuilding()]
        self.action_names=[['cooling_device','cooling_device']]
    def reset(self,seed=None):
        self.buildings=[FakeBuilding(),FakeBuilding()]
        return [0,0]
    def step(self,action):
        a=action[0]
        for i,b in enumerate(self.buildings):
            t=b.time_step
            prev=b.indoor_dry_bulb_temperature[t-1] if t else 25.
            b.indoor_dry_bulb_temperature[t]=prev-a[i]
            b.net_electricity_consumption[t]=a[i]
            b.cooling_demand[t]=a[i]
            b.time_step+=1
        return ([0,0],0,False,False,{})


def test_pulse_changes_one_building_not_other():
    env=FakeEnv()
    args=dict(env=env, cooling_indices=[0,1], low=np.array([0,0]),
              high=np.array([1,1]), building_index=0, pulse_step=14, horizon=4,seed=1)
    pb,b=evaluate_single_trial(**args,use_high=False)
    pt,t=evaluate_single_trial(**args,use_high=True)
    pp,p=evaluate_single_trial(**args,use_high=False)
    summary,_=paired_effect(b,t,p,building_index=1,pulse_step=14,high_value=1.,
                            pre_base=pb,pre_treatment=pt,pre_placebo=pp)
    assert summary['delta_temp_first_completed_c']==-1.
    assert summary['delta_temp_last_completed_c']==-1.
    assert summary['sum_net_electricity_effect']==1.
