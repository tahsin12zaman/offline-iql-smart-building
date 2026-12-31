"""Unit checks for closed-loop learned-risk / exogenous-OOD gate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

test_dir = Path(__file__).resolve().parent
module_dir = test_dir.parent / 'src_app'
sys.path.insert(0, str(module_dir if module_dir.is_dir() else test_dir))
from evaluate_citylearn_risk_ood_last_attempt import (
    parse_csv_floats, model_vector, candidate_spec, trigger_for_state,
    exogenous_score, severity, compare_pareto,
)


def state(indoor=25.7, occupied=3):
    return dict(indoor_temperature=indoor, cooling_setpoint=24., comfort_band=2.,
                upper_comfort_boundary=26., occupant_count=occupied,
                violation=indoor>26.)


def test_model_vector_matches_trace_order():
    assert np.allclose(model_vector(state(), 2),
                       [[.3, 25.7, 24., 2., 0., 1., 0.]])


def test_calibrated_signal_is_bounded():
    assert severity(3., 3., 4.) == 0.
    assert severity(3.5, 3., 4.) == .5
    assert severity(15., 3., 4.) == 1.


def test_ood_changes_risk_gate_only_when_risk_near_threshold():
    kw = dict(margin=None, cutoff=.2, strength=.1)
    assert trigger_for_state(state(), mode='risk_only', risk=.19,
                             ood_severity=1., **kw)[0] is False
    assert trigger_for_state(state(), mode='risk_plus_ood', risk=.19,
                             ood_severity=1., **kw) == (True, 'ood_incremental')
    assert trigger_for_state(state(), mode='risk_plus_ood', risk=.15,
                             ood_severity=1., **kw)[0] is False
    assert trigger_for_state(state(), mode='risk_plus_ood', risk=.19,
                             ood_severity=0., **kw)[0] is False


def test_saturated_ood_can_never_force_zero_risk_cooling():
    # The old additive rule ALWAYS intervened: 0 + 0.05 >= 0.04766.
    args = dict(mode='risk_plus_ood', margin=None,
                cutoff=.04766, strength=.05, ood_severity=1.)
    assert trigger_for_state(state(), risk=0., **args)[0] is False
    assert trigger_for_state(state(), risk=.001, **args)[0] is False


def test_ood_can_add_only_near_upper_comfort_boundary():
    args = dict(mode='risk_plus_ood', margin=None, cutoff=.2,
                strength=.5, ood_severity=1., risk=.19)
    assert trigger_for_state(state(indoor=24.5), **args)[0] is False
    assert trigger_for_state(state(indoor=25.7), **args)[0] is True


def test_all_modes_refuse_preemptive_cooling_below_setpoint():
    for mode in ('proactive', 'risk_only', 'risk_plus_ood'):
        assert trigger_for_state(state(indoor=23.9), mode=mode, risk=1.,
                                 ood_severity=1., margin=.5, cutoff=.2,
                                 strength=.5)[0] is False


def test_ood_zero_equals_risk_only_actions():
    for indoor in (23., 23.9, 24., 24.5, 25.7, 26.4):
        for risk in (0., .01, .1, .19, .2, .8):
            kw = dict(state=state(indoor=indoor), risk=risk,
                      margin=.5, cutoff=.2, strength=.1, ood_severity=0.)
            base = trigger_for_state(mode='risk_only', **kw)[0]
            gated = trigger_for_state(mode='risk_plus_ood', **kw)[0]
            assert base == gated


def test_hard_guardrail_identical_across_controllers():
    for name in ('proactive','risk_only','risk_plus_ood'):
        assert trigger_for_state(state(indoor=26.4), mode=name, risk=.0,
                                 ood_severity=0., margin=.5, cutoff=.2,
                                 strength=.1) == (True, 'shared_hard_guardrail')


def test_unoccupied_or_overcooled_no_proactive_trigger():
    for s in (state(occupied=0), state(indoor=21.5)):
        assert trigger_for_state(s, mode='risk_plus_ood', risk=1.,
                                 ood_severity=1., margin=None, cutoff=.1,
                                 strength=.1)[0] is False


def test_exogenous_uses_only_indices():
    mean=np.zeros((3,5)); obs=np.zeros(5)
    obs[0]=123. # unrelated current feature
    assert exogenous_score(obs,0,mean,np.array([1]),np.array([2,3]))==0.
    obs[1]=.5
    assert np.isclose(exogenous_score(obs,0,mean,np.array([1]),np.array([2,3])),
                      (1./3.)**.5)


def test_candidate_count_and_different_modes():
    rows = candidate_spec([.5], [.2], [.1,.2], {.2:.14})
    assert len(rows)==4
    assert {x['mode'] for x in rows} == {'proactive','risk_only','risk_plus_ood'}
    assert rows[1]['cutoff']==rows[2]['cutoff']


def test_bad_csv_values_are_rejected():
    for name in ('', '.1,.1', 'NaN', '-0.1', '2'):
        with pytest.raises(ValueError):
            parse_csv_floats(name,'budgets',lower=1e-9,upper=1.)


def test_pareto_flags_dominated_and_retains_tradeoffs():
    data=[dict(controller='proactive',parameter='a',reward=0.,
               worst_building_combined_discomfort=.1,
               net_electricity_consumption=110., interventions=1, incremental_ood_interventions=0,
               ood_alert_fraction=.0),
          dict(controller='risk_only',parameter='b',reward=0.,
               worst_building_combined_discomfort=.15,
               net_electricity_consumption=120., interventions=1, incremental_ood_interventions=0,
               ood_alert_fraction=.0),
          dict(controller='risk_plus_ood',parameter='c',reward=0.,
               worst_building_combined_discomfort=.05,
               net_electricity_consumption=150., interventions=1, incremental_ood_interventions=0,
               ood_alert_fraction=.1)]
    result=compare_pareto(data).set_index('controller')
    assert bool(result.loc['risk_only','development_pareto']) is False
    assert bool(result.loc['proactive','development_pareto']) is True
    assert bool(result.loc['risk_plus_ood','development_pareto']) is True


def test_paired_ood_increment_matches_same_scenario_seed_budget():
    from evaluate_citylearn_risk_ood_last_attempt import paired_ood_increment
    base = dict(policy_seed=0, scenario_condition='+1C', risk_budget=.2, reward=-1.)
    df = pd.DataFrame([
        dict(**base, controller='risk_only', ood_lambda=0.,
             worst_building_combined_discomfort=.15,
             net_electricity_consumption=100., interventions=10, incremental_ood_interventions=0),
        dict(**base, controller='risk_plus_ood', ood_lambda=.1,
             worst_building_combined_discomfort=.14,
             net_electricity_consumption=99., interventions=12, incremental_ood_interventions=2),
    ])
    out = paired_ood_increment(df)
    assert len(out) == 1
    assert np.isclose(out.mean_discomfort_delta.iloc[0], -.01)
    assert np.isclose(out.mean_energy_delta.iloc[0], -1)
    assert out.simultaneous_win_fraction.iloc[0] == 1.
