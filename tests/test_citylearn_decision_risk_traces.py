"""Unit tests for src_app/collect_citylearn_decision_risk_traces.py."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src_app" / "collect_citylearn_decision_risk_traces.py"
modspec = importlib.util.spec_from_file_location("decision_risk_traces", SRC)
mod = importlib.util.module_from_spec(modspec)
modspec.loader.exec_module(mod)


def example_state(*, indoor=26., upper=26.2, occupants=1, index=12):
    return dict(completed_index=index, indoor_temperature=indoor,
                cooling_setpoint=26., comfort_band=upper-26.,
                upper_comfort_boundary=upper, occupant_count=occupants,
                violation=(occupants > 0 and indoor > upper))


def test_conditions_must_be_known_and_unique():
    source = [("nominal", "Original", "/tmp/nominal", None),
              ("thermal", "+1C", "/tmp/plus1", 0.)]
    result = mod.select_scenarios(source, ["Original", "+1C"])
    assert result[0][3] == 0.
    with pytest.raises(ValueError):
        mod.select_scenarios(source, ["Original", "Original"])
    with pytest.raises(ValueError):
        mod.select_scenarios(source, ["+2C"])


def test_observation_features_are_checked_by_names():
    names = ["indoor_dry_bulb_temperature", "outdoor_dry_bulb_temperature"]
    names += [f"direct_solar_irradiance_predicted_{i}" for i in range(1,4)]
    names += [f"diffuse_solar_irradiance_predicted_{i}" for i in range(1,4)]
    spec = mod.feature_index_map(names)
    assert spec["solar"].tolist() == list(range(2,8))
    with pytest.raises(RuntimeError):
        mod.feature_index_map(names[:-1])


def test_noisy_observations_are_paired_and_do_not_modify_inputs():
    idx = {"indoor": np.array([0]), "outdoor": np.array([1]),
           "solar": np.array([2,3,4,5,6,7])}
    x = np.array([24.,30.,10.,20.,30.,40.,50.,60.],dtype=np.float32)
    original=x.copy()
    a=mod.noisy_obs(x,idx,policy_seed=0,step=13,indoor_noise=.1,
                    outdoor_noise=.1,solar_relative_noise=.01,forecast_bias=.1)
    b=mod.noisy_obs(x,idx,policy_seed=0,step=13,indoor_noise=.1,
                    outdoor_noise=.1,solar_relative_noise=.01,forecast_bias=.1)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(x,original)
    c=mod.noisy_obs(x,idx,policy_seed=0,step=13,indoor_noise=0,
                    outdoor_noise=0,solar_relative_noise=0,forecast_bias=.1)
    np.testing.assert_allclose(c[2:],x[2:]*1.1,rtol=1e-6)


def test_interventions_include_hard_guardrail_and_proactive():
    state=example_state(indoor=26.1,upper=26.2)
    assert mod.should_intervene("iql",state,.5)[0] is False
    assert mod.should_intervene("guarded",state,.5)[0] is False
    assert mod.should_intervene("proactive_no_ood",state,.5)[0] is True
    violation=example_state(indoor=26.4,upper=26.2)
    assert mod.should_intervene("guarded",violation,.5)[0] is True
    unoccupied=example_state(indoor=26.4,upper=26.2,occupants=0)
    assert mod.should_intervene("proactive_no_ood",unoccupied,.5)[0] is False
    assert mod.should_intervene("guarded",None,.5)[0] is False


def test_current_state_and_next_outcome_are_separate():
    before=example_state(indoor=26.1,upper=26.2,index=12)
    after=example_state(indoor=26.5,upper=26.2,index=13)
    before_fields=mod.state_fields(before,"decision_")
    after_fields=mod.state_fields(after,"post_")
    assert before_fields["decision_overheated"] == 0
    assert after_fields["post_overheated"] == 1
    outcome=mod.safe_label(before,after)
    assert outcome["outcome_next_overheated"] == 1
    assert outcome["outcome_state_advanced"] == 1


def test_no_lookahead_label_if_completed_index_did_not_advance():
    before=example_state(index=12)
    same=example_state(indoor=35.,index=12)
    outcome=mod.safe_label(before,same)
    assert outcome["outcome_next_completed_available"] == 0
    assert np.isnan(outcome["outcome_next_overheated"])
    assert mod.safe_label(before,None)["outcome_next_completed_available"] == 0


def test_overcooling_is_counted_as_combined_discomfort():
    state=example_state(indoor=25.5,upper=26.2)
    row=mod.state_fields(state,"post_")
    assert row["post_occupied"] == 1
    assert row["post_overheated"] == 0
    assert row["post_overcooled"] == 1
    assert row["post_combined_violation"] == 1
