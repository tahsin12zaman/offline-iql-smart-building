#!/usr/bin/env python3
"""Bounded development experiment: learned risk vs risk+OOD vs proactive.

Training is from factual IQL-only Original traces before step 480.
Evaluation uses closed-loop CityLearn rollouts. This is DEVELOPMENT ONLY:
solar biases share physical weather; policy seeds share weather; the hard
comfort guardrail and RBC use clean simulator observations (oracle-assisted).

This code does not generate genuinely independent weather trajectories, and
its development metrics cannot establish generalization or a superiority claim.

Usage:
 python src_app/evaluate_citylearn_risk_ood_last_attempt.py --seeds 0 \
   --conditions-csv=+1C --max-steps 96 --margins=0.5 \
   --budgets=0.2 --ood-lambdas=0.1 --output-prefix /tmp/risk_ood_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'external' / 'CityLearn', ROOT / 'src_app'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyze_citylearn_action_risk_feasibility import load_iql_at_risk, make_features
from collect_citylearn_decision_risk_traces import noisy_obs, feature_index_map, select_scenarios

DEFAULT_TRACE = ROOT / 'results/citylearn_decision_risk_development_decisions.csv'
DEFAULT_REF = ROOT / 'results/citylearn_time_conditioned_reference.npz'
DEFAULT_OUT = ROOT / 'results/citylearn_risk_ood_development'
DEFAULT_ENSEMBLE = ROOT / 'results/trust_ensemble'
DEFAULT_DATA = ROOT / 'data/citylearn_logged_multi.npz'


def parse_csv_floats(s, name, lower=0.0, upper=None):
    try:
        a = [float(x.strip()) for x in s.split(',')]
    except ValueError as exc:
        raise ValueError(f'Invalid {name}: {s}') from exc
    if not a or len(set(a)) != len(a) or any(
        (not np.isfinite(v)) or v < lower or (upper is not None and v >= upper)
        for v in a
    ):
        raise ValueError(f'Invalid {name}: {s}')
    return a


def model_vector(state, building_index):
    """Same feature order as make_features(state-only) on trace rows."""
    t = float(state['indoor_temperature'])
    sp = float(state['cooling_setpoint'])
    band = float(state['comfort_band'])
    return np.array([[sp + band - t, t, sp, band,
                      float(building_index == 1), float(building_index == 2),
                      float(building_index == 3)]], dtype=np.float64)


def candidate_spec(margins, budgets, lambdas, cutoffs):
    out = []
    for margin in margins:
        out.append(dict(mode='proactive', parameter=f'margin={margin:g}',
                        margin=float(margin), cutoff=None, strength=0., budget=None))
    for budget in budgets:
        threshold = cutoffs[budget]
        out.append(dict(mode='risk_only', parameter=f'budget={budget:g}',
                        margin=None, cutoff=float(threshold), strength=0., budget=budget))
        for strength in lambdas:
            out.append(dict(mode='risk_plus_ood',
                            parameter=f'budget={budget:g};lambda={strength:g}',
                            margin=None, cutoff=float(threshold), strength=float(strength), budget=budget))
    return out


def trigger_for_state(state, *, mode, risk, ood_severity, margin, cutoff, strength):
    """Shared thermal guardrail and bounded, *conditional* OOD risk adjustment.

    `strength` is now a RELATIVE risk multiplier (e.g. 0.1 = up to 10%).
    OOD cannot independently force fallback at zero/low risk; its incremental
    intervention must be close to the upper thermal boundary. The common
    no-preemptive-cooling-below-setpoint rule applies to all controllers.
    This mitigates a failure mode; it does NOT establish controller benefit.
    """
    if state is None:
        return False, 'no_completed_state'
    if bool(state['violation']):
        return True, 'shared_hard_guardrail'
    if float(state['occupant_count']) <= 0:
        return False, 'unoccupied'
    t = float(state['indoor_temperature'])
    sp = float(state['cooling_setpoint'])
    band = float(state['comfort_band'])
    if not np.isfinite([t, sp, band]).all():
        raise ValueError('Nonfinite thermal state')
    # A fallback intended to prevent overheating must not proactively cool an
    # already-below-setpoint building. Hard overheating violations are above.
    if t < sp:
        return False, 'below_setpoint'
    if mode == 'proactive':
        flag = t > sp + band - float(margin)
        return bool(flag), 'proactive_margin' if flag else 'none'
    if risk is None or not np.isfinite(risk):
        return False, 'invalid_risk'
    risk = float(risk)
    if not (0 <= risk <= 1):
        raise ValueError('Risk probability must be in [0, 1]')
    if cutoff is None or not np.isfinite(cutoff) or not 0 < cutoff <= 1:
        raise ValueError('Risk cutoff must be in (0, 1]')
    # Evaluate the exact same base risk policy in both arms.
    base_alarm = risk >= cutoff
    if mode == 'risk_only':
        return base_alarm, 'risk_only' if base_alarm else 'none'
    if mode == 'risk_plus_ood':
        if base_alarm:
            return True, 'risk_base'
        if not np.isfinite([ood_severity, strength]).all() or strength < 0:
            raise ValueError('OOD severity/weight must be finite and nonnegative')
        if ood_severity <= 0 or strength == 0:
            return False, 'none'
        # Only add OOD-triggered *incremental* interventions in a plausible
        # overheating region, not across every safe occupied timestep.
        if t < sp + band - 0.75:
            return False, 'outside_incremental_thermal_zone'
        # In contrast to the old ADDITIVE boost, risk=0 stays exactly zero.
        # Cap the extra relative weighting to 50%; no OOD term can itself
        # exceed the (possibly very small) training-calibrated risk threshold.
        boosted_risk = risk * (1.0 + min(float(strength), 0.5)
                                     * float(np.clip(ood_severity, 0., 1.)))
        alarm = boosted_risk >= cutoff
        return bool(alarm), 'ood_incremental' if alarm else 'none'
    raise ValueError(mode)


def exogenous_score(obs, t, mean, outdoor_idx, solar_idx):
    """Shift score based on exogenous observation residuals only.

    Scales (0.5 C / max(5% irradiance, 15)) are declared *a priori*.
    The final threshold is calibrated from early Original IQL traces.
    No indoor state or comfort outcome enters this shift detector.
    """
    if t < 0 or t >= len(mean):
        raise ValueError(f'Step {t} outside nominal time reference')
    x = np.asarray(obs, dtype=float)
    base = mean[t]
    out_z = (x[outdoor_idx] - base[outdoor_idx]) / .5
    sun_scale = np.maximum(np.abs(base[solar_idx]) * .05, 15.)
    sun_z = (x[solar_idx] - base[solar_idx]) / sun_scale
    z = np.concatenate((np.ravel(out_z), np.ravel(sun_z)))
    return float(np.sqrt(np.mean(z**2)))


def severity(score, q95, q99):
    """Bounded signal; lambda has an interpretable 0..lambda max risk boost."""
    return float(np.clip((score - q95) / max(q99 - q95, .1), 0., 1.))


def train_components(trace_path, reference_path, train_end, budgets):
    eligible = load_iql_at_risk(trace_path)
    early = eligible.loc[eligible.scenario_condition.eq('Original') &
                         eligible.step.lt(train_end)].copy()
    if early.empty or early.outcome_next_overheated.nunique() != 2:
        raise ValueError('Not enough positive and negative early Original labels')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=3000))
    model.fit(make_features(early, include_action=False),
              early.outcome_next_overheated.astype(int))
    predicted = model.predict_proba(make_features(early, include_action=False))[:, 1]
    cutoffs = {budget: float(np.quantile(predicted, 1. - budget)) for budget in budgets}

    with np.load(reference_path, allow_pickle=False) as ref:
        if 'time_mean' not in ref:
            raise ValueError('Reference requires time_mean')
        nominal_mean = np.asarray(ref['time_mean'], dtype=np.float64)
    # Identify exogenous dimensions using the *actual CityLearn observation names*.
    # The collector recorded obs_00..obs_51; the experiment checks consistency
    # against the env's names on every rollout.
    from citylearn.citylearn import CityLearnEnv
    from evaluate_citylearn_trust_aware import ORIGINAL_SCHEMA
    env = CityLearnEnv(str(ORIGINAL_SCHEMA), central_agent=True)
    try:
        names = list(env.observation_names[0])
    finally:
        env.close()
    obs_cols = [f'obs_{i:02d}' for i in range(len(names))]
    if nominal_mean.ndim != 2 or nominal_mean.shape[1] != len(names):
        raise ValueError(f'Unexpected time reference shape {nominal_mean.shape}; obs names {len(names)}')
    index = feature_index_map(names)
    # Dataset always uses the same schema; take Original IQL steps only.
    with pd.read_csv(trace_path, usecols=['controller', 'scenario_condition',
                                          'policy_seed', 'step', *obs_cols],
                     chunksize=100000) as iterator:
        original = pd.concat([
            block.loc[block.controller.eq('iql') &
                      block.scenario_condition.eq('Original') &
                      block.step.lt(train_end)]
            for block in iterator
        ], ignore_index=True)
    original = original.drop_duplicates(['policy_seed', 'step'])
    if len(original) == 0:
        raise ValueError('No Original nominal observations for detector calibration')
    original = original.dropna(subset=obs_cols)
    samples = np.array([
        exogenous_score(row[1][obs_cols].to_numpy(dtype=float),
                        int(row[1]['step']), nominal_mean,
                        index['outdoor'], index['solar'])
        for row in original.iterrows()
    ], dtype=float)
    q95, q99 = np.quantile(samples, [.95, .99])
    if not np.all(np.isfinite([q95, q99])):
        raise ValueError('Invalid OOD calibration quantiles')
    report = dict(train_rows=int(len(early)), positive=int(early.outcome_next_overheated.sum()),
                  train_ending_step_exclusive=int(train_end),
                  nominal_shift_rows=int(len(samples)),
                  exogenous_q95=float(q95), exogenous_q99=float(q99),
                  cutoffs={str(k): v for k, v in cutoffs.items()},
                  risk_model_features='thermal state and building identity (NO proposed action)',
                  ood_features='exogenous outdoor temperature and solar forecast only')
    return model, cutoffs, nominal_mean, index, (q95, q99), names, report


def run_one(*, policy, spec, seed, scenario, model, nominal_mean, original_indices,
            quantiles, names, max_steps, indoor_noise, outdoor_noise, solar_noise):
    from citylearn.citylearn import CityLearnEnv
    from citylearn.agents.rbc import BasicRBC
    from evaluate_citylearn_guarded_v2 import (
        obs_to_array, reward_to_float, collect_metrics, get_completed_comfort_state, take_step)
    from evaluate_citylearn_trust_aware import get_rbc_observations
    family, condition, schema, bias = scenario
    env = CityLearnEnv(str(schema), central_agent=True)
    try:
        if list(env.observation_names[0]) != names:
            raise ValueError(f'Observation names differ for {condition}')
        idx = feature_index_map(names)
        if not (np.array_equal(idx['outdoor'], original_indices['outdoor'])
                and np.array_equal(idx['solar'], original_indices['solar'])):
            raise ValueError('Exogenous index changed between scenarios')
        action_names = list(env.action_names[0])
        cooling = [i for i, name in enumerate(action_names) if name == 'cooling_device']
        if len(cooling) != len(env.buildings):
            raise ValueError('Expected one cooling_device per building')
        bounds = env.action_space[0]
        lo = np.asarray(bounds.low, dtype=np.float32).reshape(-1)
        hi = np.asarray(bounds.high, dtype=np.float32).reshape(-1)
        rbc = BasicRBC(env)
        raw_obs = env.reset()
        obs = obs_to_array(raw_obs)
        n_steps, reward_sum, triggers, changed, ood_events = 0, 0., 0, 0, 0
        q95, q99 = quantiles
        reasons = {}
        for t in range(max_steps):
            x = noisy_obs(obs, idx, policy_seed=seed, step=t,
                          indoor_noise=indoor_noise, outdoor_noise=outdoor_noise,
                          solar_relative_noise=solar_noise, forecast_bias=bias)
            raw_ood = exogenous_score(x, t, nominal_mean,
                                     idx['outdoor'], idx['solar'])
            shift_strength = severity(raw_ood, q95, q99)
            ood_events += int(shift_strength > 0)
            proposed = np.asarray(policy.predict(x.reshape(1, -1))[0],
                                  dtype=np.float32).reshape(-1)
            proposed = np.clip(proposed, lo, hi)
            if proposed.shape != lo.shape:
                raise ValueError('IQL action dimension mismatch')
            action = proposed.copy()
            states = [get_completed_comfort_state(b) for b in env.buildings]
            decisions = []
            for b_index, state in enumerate(states, start=1):
                p = None
                if state is not None and state['occupant_count'] > 0:
                    p = float(model.predict_proba(model_vector(state, b_index))[0, 1])
                flag, reason = trigger_for_state(
                    state, mode=spec['mode'], risk=p, ood_severity=shift_strength,
                    margin=spec['margin'], cutoff=spec['cutoff'],
                    strength=spec['strength'])
                decisions.append((flag, reason))
            if any(flag for flag, _ in decisions):
                rbc_action = np.asarray(
                    rbc.predict(get_rbc_observations(raw_obs), deterministic=True),
                    dtype=np.float32).reshape(-1)
                if rbc_action.shape != action.shape:
                    raise ValueError('RBC action dimension mismatch')
                rbc_action = np.clip(rbc_action, lo, hi)
                for b_i, (flag, reason) in enumerate(decisions):
                    if flag:
                        j = cooling[b_i]
                        changed += int(abs(float(action[j] - rbc_action[j])) > 1e-6)
                        action[j] = rbc_action[j]
                        triggers += 1
                        reasons[reason] = reasons.get(reason, 0) + 1
            raw_obs, reward, done, _ = take_step(env, action)
            obs = obs_to_array(raw_obs)
            reward_sum += reward_to_float(reward)
            n_steps += 1
            if done:
                break
        metrics = collect_metrics(env, reward_sum, n_steps)
        metrics.update(policy_seed=int(seed), scenario_family=family,
                       scenario_condition=condition,
                       controller=spec['mode'], parameter=spec['parameter'],
                       risk_budget=spec['budget'], ood_lambda=spec['strength'],
                       interventions=int(triggers), actual_action_changes=int(changed),
                       ood_alert_fraction=float(ood_events / max(n_steps, 1)),
                       incremental_ood_interventions=int(reasons.get('ood_incremental', 0)),
                       reasons=json.dumps(reasons, sort_keys=True))
        return metrics
    finally:
        env.close()


def compare_pareto(rows):
    """Development-only mean summary; seeds/conditions NOT independent weather."""
    df = pd.DataFrame(rows)
    keys = ['controller', 'parameter']
    report = (df.groupby(keys, as_index=False)
              .agg(runs=('reward', 'size'),
                   mean_worst_combined=('worst_building_combined_discomfort', 'mean'),
                   mean_net_electricity=('net_electricity_consumption', 'mean'),
                   mean_interventions=('interventions', 'mean'),
                   mean_incremental_ood_interventions=('incremental_ood_interventions', 'mean'),
                   mean_ood_alert_fraction=('ood_alert_fraction', 'mean')))
    report['development_pareto'] = True
    for i, row in report.iterrows():
        dominates = ((report['mean_worst_combined'] <= row['mean_worst_combined']) &
                     (report['mean_net_electricity'] <= row['mean_net_electricity']) &
                     ((report['mean_worst_combined'] < row['mean_worst_combined']) |
                      (report['mean_net_electricity'] < row['mean_net_electricity'])))
        report.loc[i, 'development_pareto'] = not bool(dominates.any())
    return report.sort_values(['mean_worst_combined', 'mean_net_electricity'])



def paired_ood_increment(detail):
    """Within matched seed/scenario/budget, quantify OOD's *incremental* effect.

    These are development means over correlated simulations, NOT a CI or
    independent weather validation. Lower deltas are better for comfort/energy.
    """
    ids = ['policy_seed', 'scenario_condition', 'risk_budget']
    without = detail.loc[detail.controller.eq('risk_only')].set_index(ids)
    with_ood = detail.loc[detail.controller.eq('risk_plus_ood')].copy()
    metrics = ['worst_building_combined_discomfort', 'net_electricity_consumption',
               'interventions']
    base = without[metrics].rename(columns={k: f'baseline_{k}' for k in metrics})
    join = with_ood.join(base, on=ids, how='left', validate='many_to_one')
    if join[[f'baseline_{k}' for k in metrics]].isna().any().any():
        raise AssertionError('Missing matching risk-only controller run')
    for k in metrics:
        join[f'delta_{k}'] = join[k] - join[f'baseline_{k}']
    join['simultaneous_win'] = ((join['delta_worst_building_combined_discomfort'] < 0)
                                & (join['delta_net_electricity_consumption'] <= 0))
    return (join.groupby(['risk_budget', 'ood_lambda'], as_index=False)
            .agg(paired_rollouts=('reward', 'size'),
                 mean_discomfort_delta=('delta_worst_building_combined_discomfort', 'mean'),
                 mean_energy_delta=('delta_net_electricity_consumption', 'mean'),
                 mean_intervention_delta=('delta_interventions', 'mean'),
                 mean_incremental_ood_interventions=('incremental_ood_interventions', 'mean'),
                 simultaneous_win_fraction=('simultaneous_win', 'mean')))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--trace', type=Path, default=DEFAULT_TRACE)
    p.add_argument('--reference', type=Path, default=DEFAULT_REF)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--ensemble-dir', type=Path, default=DEFAULT_ENSEMBLE)
    p.add_argument('--output-prefix', type=Path, default=DEFAULT_OUT)
    p.add_argument('--scenarios-json', type=Path, default=None,
                   help='Independent held-out scenario manifest (requires --frozen-candidates)')
    p.add_argument('--frozen-candidates', type=Path, default=None,
                   help='Frozen candidate list JSON, selected before held-out evaluation')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--conditions-csv', default='+1C,-10%,+10%')
    p.add_argument('--max-steps', type=int, default=719)
    p.add_argument('--train-end', type=int, default=480)
    p.add_argument('--margins', default='0.25,0.5,0.75,1.0')
    p.add_argument('--budgets', default='0.1,0.2,0.3,0.4')
    p.add_argument('--ood-lambdas', default='0.05,0.1')
    p.add_argument('--indoor-noise', type=float, default=.1)
    p.add_argument('--outdoor-noise', type=float, default=.1)
    p.add_argument('--solar-noise', type=float, default=.01)
    a = p.parse_args(argv)
    try:
        margins = parse_csv_floats(a.margins, 'margins')
        budgets = parse_csv_floats(a.budgets, 'budgets', lower=1e-9, upper=1.)
        lambdas = parse_csv_floats(a.ood_lambdas, 'ood lambdas', lower=1e-9)
        conditions = [x.strip() for x in a.conditions_csv.split(',')]
        if not conditions or any(not x for x in conditions) or len(set(conditions)) != len(conditions):
            raise ValueError('Provide distinct nonempty scenario names')
        if len(a.seeds) != len(set(a.seeds)) or not a.seeds or min(a.seeds) < 0:
            raise ValueError('Provide distinct nonnegative seeds')
        if not 1 <= a.max_steps <= 719 or not 8 <= a.train_end <= 719:
            raise ValueError('Invalid max-steps or train-end')
        if any((not np.isfinite(v)) or v < 0 for v in
               (a.indoor_noise, a.outdoor_noise, a.solar_noise)):
            raise ValueError('Noise must be nonnegative and finite')
    except ValueError as exc:
        p.error(str(exc))
    if a.scenarios_json is not None and a.frozen_candidates is None:
        p.error('Held-out scenario manifest requires --frozen-candidates; never tune on final test')
    from evaluate_citylearn_guarded_v2 import load_iql_model
    if a.scenarios_json is not None:
        manifest = json.loads(a.scenarios_json.read_text())
        if not isinstance(manifest, dict) or not isinstance(manifest.get('scenarios'), list):
            p.error('--scenarios-json must contain a scenarios list')
        registry = []
        for item in manifest['scenarios']:
            try:
                registry.append((str(item['family']), str(item['condition']),
                                 str(Path(item['schema']).expanduser().resolve()),
                                 float(item.get('forecast_bias', 0.))))
            except (TypeError, ValueError, KeyError) as exc:
                p.error(f'Invalid heldout scenario: {exc}')
    else:
        import evaluate_citylearn_temporal_trust_closedloop as temporal
        registry = temporal.get_scenarios()
    selected = select_scenarios(registry, conditions)
    for _, _, path, _ in selected:
        if not path.is_file():
            raise FileNotFoundError(path)
    model, cutoffs, mean, index, quantiles, names, train_info = train_components(
        a.trace, a.reference, a.train_end, budgets)
    if a.frozen_candidates is not None:
        specs = json.loads(a.frozen_candidates.read_text())
        if not isinstance(specs, list) or not specs:
            p.error('Frozen candidate file must be a nonempty list')
        keys = {'mode', 'parameter', 'margin', 'cutoff', 'strength', 'budget'}
        if any(not isinstance(x, dict) or set(x) != keys or
               x['mode'] not in ('proactive', 'risk_only', 'risk_plus_ood')
               for x in specs):
            p.error('Frozen candidate file has an invalid candidate specification')
        # If risk+OOD is evaluated, insist on exact matched risk-only controls.
        match = {(x['budget'], x['cutoff']) for x in specs if x['mode'] == 'risk_only'}
        if any((x['budget'], x['cutoff']) not in match
               for x in specs if x['mode'] == 'risk_plus_ood'):
            p.error('Each frozen risk+OOD candidate needs a matched risk-only candidate')
    else:
        specs = candidate_spec(margins, budgets, lambdas, cutoffs)
    output = a.output_prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, Path(str(output) + '_risk_model.joblib'))
    Path(str(output) + '_candidates.json').write_text(json.dumps(specs, indent=2))
    print('\nTRAINING SUMMARY')
    print(json.dumps(train_info, indent=2))
    print(f'Candidates: {len(specs)}; evaluated on: {conditions}')
    records = []
    for seed in a.seeds:
        model_file = a.ensemble_dir / f'citylearn_iql_seed_{seed}.d3'
        if not model_file.is_file():
            raise FileNotFoundError(model_file)
        policy = load_iql_model(a.data, model_file)
        for scenario in selected:
            for spec in specs:
                print(f"seed={seed} scenario={scenario[1]} {spec['mode']} {spec['parameter']}",
                      flush=True)
                result = run_one(
                    policy=policy, spec=spec, seed=seed, scenario=scenario,
                    model=model, nominal_mean=mean, original_indices=index,
                    quantiles=quantiles, names=names, max_steps=a.max_steps,
                    indoor_noise=a.indoor_noise, outdoor_noise=a.outdoor_noise,
                    solar_noise=a.solar_noise)
                records.append(result)
    detail = pd.DataFrame(records)
    summary = compare_pareto(records)
    increment = paired_ood_increment(detail)
    detail.to_csv(Path(str(output) + '_runs.csv'), index=False)
    summary.to_csv(Path(str(output) + '_pareto.csv'), index=False)
    increment.to_csv(Path(str(output) + '_ood_increment.csv'), index=False)
    config = dict(train=train_info, conditions=conditions, seeds=a.seeds,
                  max_steps=a.max_steps, candidates=specs,
                  goal='screen risk-only and risk+OOD vs tuned proactive on development conditions',
                  outcome='worst building combined comfort violation rate vs total net electricity',
                  independence='NOT independent weather: solar biases and seeds share trajectories',
                  data_leakage='training only factual early Original IQL decisions',
                  data_access='oracle clean completed simulator state and clean RBC input; same for all modes',
                  design_change='bounded relative OOD risk adjustment, near-upper-only incremental fallback, shared below-setpoint suppression',
                  frozen_candidates=bool(a.frozen_candidates),
                  external_scenarios=bool(a.scenarios_json),
                  final_claim='NOT justified without independent unseen weather/building trajectories')
    Path(str(output) + '_config.json').write_text(json.dumps(config, indent=2))
    print('\nDEVELOPMENT PARETO SUMMARY (not held-out evidence)')
    print(summary[['controller', 'parameter', 'runs', 'mean_worst_combined',
                   'mean_net_electricity', 'mean_interventions',
                   'mean_incremental_ood_interventions', 'development_pareto']]
          .to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    print('\nOOD MINUS MATCHED RISK-ONLY (same cutoff, development only)')
    print(increment.to_string(index=False, float_format=lambda x: f'{x:+.5f}'))
    print('\nOUTPUT FILES:')
    for name in ('runs.csv', 'pareto.csv', 'ood_increment.csv', 'config.json', 'risk_model.joblib', 'candidates.json'):
        print(' ', str(output) + '_' + name)
    print('CAUTION: Development comparisons are not independent weather validation.')
    print('CAUTION: Never select final-test thresholds using final-test results.')


if __name__ == '__main__':
    main()
