"""Unit tests for the matched temporal OOD vs non-OOD proactive ablation.

Place at tests/test_citylearn_temporal_vs_heuristic.py.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src_app" / "evaluate_citylearn_temporal_vs_heuristic.py"
SPEC = importlib.util.spec_from_file_location("temporal_heuristic_ablation", SOURCE)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def dummy_state(*, occupied=True, temperature=25.8, upper=26.0, violation=False):
    return dict(
        occupant_count=(1 if occupied else 0),
        indoor_temperature=temperature,
        upper_comfort_boundary=upper,
        violation=violation,
    )


def test_heuristic_does_not_need_ood_and_guarded_waits_for_violation():
    risk = dummy_state(temperature=25.8, upper=26.0)
    assert mod.intervention_rule("guarded", risk, .5, False)[0] is False
    assert mod.intervention_rule("proactive_no_ood", risk, .5, False)[0] is True
    assert mod.intervention_rule("temporal_p99_24", risk, .5, False)[0] is False
    assert mod.intervention_rule("temporal_p99_24", risk, .5, True)[0] is True


def test_hard_violations_trigger_all_arms_and_unoccupied_only_hard():
    for controller in mod.CONTROLLERS:
        assert mod.intervention_rule(controller, dummy_state(violation=True), .5, False)[0]
        assert not mod.intervention_rule(controller, dummy_state(occupied=False), .5, True)[0]
        assert not mod.intervention_rule(controller, None, .5, True)[0]


def test_causal_mean_has_no_future_leakage_and_truncates():
    smoother = mod.CausalMean(window=3)
    assert [smoother.update(x) for x in [1., 2., 3., 9.]] == [1., 1.5, 2., 14./3.]
    with pytest.raises(ValueError):
        mod.CausalMean(window=0)


def test_noise_is_deterministic_by_seed_step_and_does_not_mutate_clean():
    spec = dict(indoor=np.array([0]), outdoor=np.array([1]), solar=np.array([2,3,4,5,6,7]))
    x = np.array([22., 31., 10., 20., 30., 40., 50., 60.], dtype=np.float32)
    original = x.copy()
    a = mod.corrupt_obs(x, spec, seed=7, step=8, forecast_bias=.1)
    b = mod.corrupt_obs(x, spec, seed=7, step=8, forecast_bias=.1)
    c = mod.corrupt_obs(x, spec, seed=7, step=9, forecast_bias=.1)
    np.testing.assert_array_equal(a,b)
    assert not np.array_equal(a,c)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(
        mod.corrupt_obs(x, spec, seed=7, step=8, indoor_std=0,
                        outdoor_std=0, solar_rel_std=0, forecast_bias=.25)[2:],
        original[2:] * 1.25,
    )


def test_layout_catches_mismatch():
    names = ["indoor_dry_bulb_temperature", "outdoor_dry_bulb_temperature"]
    names += [f"diffuse_solar_irradiance_predicted_{i}" for i in range(1,4)]
    names += [f"direct_solar_irradiance_predicted_{i}" for i in range(1,4)]
    spec = mod.make_noise_specs(names)
    assert len(spec["solar"]) == 6
    with pytest.raises(RuntimeError):
        mod.make_noise_specs(names[:-1])


def test_calibration_uses_synthetic_noise_not_test_rollouts():
    spec = dict(indoor=np.array([0]), outdoor=np.array([1]), solar=np.array([2,3,4,5,6,7]))
    means = np.ones((12,8), dtype=np.float64)
    stds = np.ones_like(means)
    mask = np.ones(8,dtype=bool)
    a = mod.calibrate_nominal_p99(means,stds,mask,spec,calibration_seeds=3,
                                  window=3,max_steps=12)
    b = mod.calibrate_nominal_p99(means,stds,mask,spec,calibration_seeds=3,
                                  window=3,max_steps=12)
    assert np.isfinite(a) and a>0 and a==b
    assert mod.state_score(means[0],0,means,stds,mask) == 0


def test_paired_comparison_detects_pareto_tradeoff():
    base = dict(seed=0,shift_family="nominal",condition="Original",forecast_bias=0.,
                worst_building_combined_discomfort=.4,
                worst_building_overheating_discomfort=.3,
                net_electricity_consumption=100.,electricity_cost=10.,
                reward=-100.,intervention_count=20,low_trust_fraction=np.nan)
    guarded = dict(base,controller="guarded")
    proactive = dict(base,controller="proactive_no_ood",
                     worst_building_combined_discomfort=.2,
                     net_electricity_consumption=110.)
    temporal = dict(base,controller="temporal_p99_24",
                    worst_building_combined_discomfort=.3,
                    net_electricity_consumption=105.,low_trust_fraction=.02)
    pairs = mod.make_pairs(pd.DataFrame([guarded,proactive,temporal]))
    compare = pairs.set_index("baseline").loc["proactive_no_ood"]
    assert compare.combined_discomfort_reduction_pct < 0
    assert compare.energy_change_pct < 0
    assert not compare.temporal_dominates
    assert not compare.baseline_dominates
    agg = mod.aggregate_pairs(pairs)
    assert len(agg) == 2 and set(agg.n_seeds)=={1}
    assert agg.combined_discomfort_reduction_pct_ci95_halfwidth.isna().all()


def test_scenario_selection_is_strict():
    scenarios = [("nominal", "Original", "/tmp/fake.json", None),
                 ("solar_forecast", "+10%", "/tmp/fake2.json", .1)]
    assert len(mod.select_scenarios(scenarios,["Original","+10%"]))==2
    with pytest.raises(ValueError):
        mod.select_scenarios(scenarios,["Original","Original"])
    with pytest.raises(ValueError):
        mod.select_scenarios(scenarios,["NotFound"])
