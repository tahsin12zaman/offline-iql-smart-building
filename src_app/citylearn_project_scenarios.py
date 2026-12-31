"""Reproducible temperature stress scenarios for the integrated application."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd

SCENARIOS = {'nominal': 0.0, 'warm': 1.5, 'hot': 2.5}
SCENARIO_NAMES = {'nominal': 'Original weather', 'warm': '+1.5°C outdoor temperature',
                  'hot': '+2.5°C outdoor temperature'}
TEMP_COLUMNS = ('outdoor_dry_bulb_temperature',
                'outdoor_dry_bulb_temperature_predicted_1',
                'outdoor_dry_bulb_temperature_predicted_2',
                'outdoor_dry_bulb_temperature_predicted_3')


@contextmanager
def scenario_schema(source, scenario):
    """Never edit the original dataset. A shifted copy lives only for this run."""
    source = Path(source).resolve()
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario}')
    delta = SCENARIOS[scenario]
    if delta == 0:
        yield source
        return
    obj = json.loads(source.read_text())
    if obj.get('root_directory') not in (None, str(source.parent)):
        raise ValueError('Unexpected schema root; cannot safely make shifted copy')
    if any(b.get('weather') != 'weather.csv' for b in obj['buildings'].values() if b.get('include', True)):
        raise ValueError('Expected shared weather.csv for included buildings')
    with tempfile.TemporaryDirectory(prefix='citylearn_project_weather_') as tmp:
        dest = Path(tmp)/'dataset'
        shutil.copytree(source.parent, dest)
        weather = dest/'weather.csv'
        original = pd.read_csv(weather)
        changed = original.copy()
        for col in TEMP_COLUMNS:
            values = pd.to_numeric(original[col], errors='raise')
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite weather column {col}')
            changed[col] = values + delta
        changed.to_csv(weather, index=False)
        check = pd.read_csv(weather)
        for col in TEMP_COLUMNS:
            np.testing.assert_allclose(check[col]-original[col],delta,atol=1e-8,rtol=0)
        pd.testing.assert_frame_equal(check.drop(columns=list(TEMP_COLUMNS)),
            original.drop(columns=list(TEMP_COLUMNS)),check_exact=False,rtol=1e-12,atol=1e-12)
        obj['root_directory'] = str(dest)
        schema = dest/source.name
        schema.write_text(json.dumps(obj,indent=2))
        yield schema


def matched_reference(schema, nominal_schema, policy, nominal, seed, stop):
    """Build a scenario-specific IQL trajectory; never fit on these outcomes."""
    from citylearn.citylearn import CityLearnEnv
    from collect_citylearn_action_outcomes import flatten, take_step, cooling_indices
    orig = CityLearnEnv(str(nominal_schema), central_agent=True)
    try:
        names = list(orig.observation_names[0]); actions = list(orig.action_names[0])
        low = np.asarray(orig.action_space[0].low); high = np.asarray(orig.action_space[0].high)
    finally:
        orig.close()
    env = CityLearnEnv(str(schema), central_agent=True)
    try:
        if names != list(env.observation_names[0]) or actions != list(env.action_names[0]):
            raise ValueError('Scenario changed observation or action ordering')
        np.testing.assert_array_equal(low,env.action_space[0].low)
        np.testing.assert_array_equal(high,env.action_space[0].high)
        ci = np.asarray(cooling_indices(env)); ti = np.asarray([i for i,n in enumerate(names) if n=='indoor_dry_bulb_temperature'])
        np.testing.assert_array_equal(ci, nominal['cooling_action_indices'])
        np.testing.assert_array_equal(ti, nominal['indoor_observation_indices'])
        if len(names)!=nominal['observations'].shape[1]: raise ValueError('Unexpected observation dimension')
        obs = flatten(env.reset(seed=seed)); previous=None; records=[]
        for t in range(stop):
            raw=np.asarray(policy.predict(obs.reshape(1,-1))[0],dtype=np.float32).reshape(-1)
            if raw.shape!=low.shape or not np.isfinite(raw).all(): raise ValueError('Invalid IQL output')
            action=np.clip(raw,low.astype(np.float32),high.astype(np.float32))
            row,obs=take_step(env,obs,action,episode=0,step=t,last_completed_temperature=previous)
            records.append(row); previous=row['post_action_temperature_c'].copy()
            if row['terminal'] and t+1<stop: raise ValueError('Incomplete reference trajectory')
        mapping={'observations':'pre_observation','actions':'action',**{k:k for k in ('post_action_temperature_c','post_action_net_electricity','post_action_cooling_demand')}}
        result={k:np.stack([r[v] for r in records]) for k,v in mapping.items()}
        result.update(cooling_action_indices=ci,indoor_observation_indices=ti)
        if not np.isin(result['observations'][:,[28,39,50]],[0.,1.]).all(): raise ValueError('Invalid outage signals')
        return result
    finally:
        env.close()
