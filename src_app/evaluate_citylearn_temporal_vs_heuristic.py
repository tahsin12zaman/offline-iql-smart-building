"""Matched closed-loop ablation: calibrated temporal OOD gate vs proactive cooling.

Place at src_app/evaluate_citylearn_temporal_vs_heuristic.py.

This is a self-contained, *new* controlled evaluation using the same CityLearn
schemas and learned policies as the earlier work. It does NOT retroactively
reproduce the older shared-noise program's RNG stream or threshold calibration.
The nominal P99 is recomputed on independent synthetic noise draws applied to
its saved time-conditioned reference trace, without using shifted test rollouts.

Each controller receives exactly the same deterministic noisy observation at
step t, for the same seed/scenario. The IQL policy and temporal OOD scorer both
receive this observation. The BasicRBC fallback and completed comfort state are
still clean simulator-oracle signals, as in the earlier work.

Controllers:
  guarded           hard thermal violation -> RBC cooling
  proactive_no_ood  hard violation OR occupied near upper comfort boundary
  temporal_p99_24   hard violation OR (causal 24-step OOD alarm AND near upper)

The metric comparison is *paired by policy seed and scenario*. Five policy seeds
on the same building/weather trajectory are not five independent environment
realizations. Confidence intervals describe variation over trained policies.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
SRC_APP = ROOT / "src_app"
if str(SRC_APP) not in sys.path:
    sys.path.insert(0, str(SRC_APP))

CONTROLLERS = ("guarded", "proactive_no_ood", "temporal_p99_24")
METRICS = (
    "worst_building_combined_discomfort",
    "worst_building_overheating_discomfort",
    "net_electricity_consumption",
    "electricity_cost",
    "reward",
    "intervention_count",
)
KEYS = ("seed", "shift_family", "condition", "forecast_bias")
DEFAULT_RESULTS = ROOT / "results" / "citylearn_temporal_vs_heuristic"
DEFAULT_REF = ROOT / "results" / "citylearn_time_conditioned_reference.npz"
DEFAULT_DATA = ROOT / "data" / "citylearn_logged_multi.npz"
DEFAULT_ENSEMBLE = ROOT / "results" / "trust_ensemble"


def make_noise_specs(names):
    """Observation names come from the actual central-agent CityLearn schema."""
    indoor = np.array([i for i, n in enumerate(names)
                       if n == "indoor_dry_bulb_temperature"], dtype=int)
    outdoor = np.array([i for i, n in enumerate(names)
                        if n == "outdoor_dry_bulb_temperature"], dtype=int)
    solar = np.array([i for i, n in enumerate(names)
                      if "solar_irradiance_predicted" in n], dtype=int)
    # These are the SIX forecast features used by the previous solar-shift study.
    if len(indoor) == 0 or len(outdoor) == 0 or len(solar) != 6:
        raise RuntimeError(
            "Unexpected observation layout. Expected >=1 indoor, >=1 outdoor "
            f"and exactly 6 solar forecast features; got {len(indoor)}, "
            f"{len(outdoor)}, {len(solar)}. Names: {list(names)}"
        )
    return dict(indoor=indoor, outdoor=outdoor, solar=solar)


def corrupt_obs(clean, names_spec, *, seed, step, indoor_std=0.1,
                outdoor_std=0.1, solar_rel_std=0.01, forecast_bias=0.0):
    """Same per-step noisy policy+detector input, seeded independently of actions.

    Solar forecast bias is applied to exactly the forecast inputs (not the
    measured irradiance, weather generation, or physical building state).
    """
    a = np.asarray(clean, dtype=np.float32).reshape(-1).copy()
    if forecast_bias:
        a[names_spec["solar"]] *= 1.0 + float(forecast_bias)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step), 81011]))
    if len(names_spec["indoor"]):
        a[names_spec["indoor"]] += rng.normal(0, indoor_std, len(names_spec["indoor"]))
    if len(names_spec["outdoor"]):
        a[names_spec["outdoor"]] += rng.normal(0, outdoor_std, len(names_spec["outdoor"]))
    if len(names_spec["solar"]):
        a[names_spec["solar"]] *= 1.0 + rng.normal(0, solar_rel_std, len(names_spec["solar"]))
    return a


def state_score(obs, step, time_mean, safe_std, active_mask):
    step = min(int(step), len(time_mean) - 1)
    z = (np.asarray(obs, dtype=np.float64) - time_mean[step]) / safe_std[step]
    active = z[active_mask]
    if not len(active):
        raise ValueError("No active OOD features")
    return float(np.sqrt(np.mean(np.square(active))))


class CausalMean:
    def __init__(self, window=24):
        if not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer")
        self.history = deque(maxlen=window)

    def update(self, value):
        self.history.append(float(value))
        return float(np.mean(self.history))


def intervention_rule(controller, state, risk_margin, low_trust=False):
    """Rule tested in all arms; never OOD-gate a hard comfort violation."""
    if controller not in CONTROLLERS:
        raise ValueError(controller)
    if not np.isfinite(risk_margin) or risk_margin < 0:
        raise ValueError("risk margin must be finite and nonnegative")
    if state is None:
        return False, "none"
    if bool(state["violation"]):
        return True, "hard_violation"
    occupied = float(state["occupant_count"]) > 0
    near = float(state["indoor_temperature"]) > (
        float(state["upper_comfort_boundary"]) - risk_margin
    )
    if not (occupied and near):
        return False, "none"
    if controller == "proactive_no_ood":
        return True, "temperature_risk"
    if controller == "temporal_p99_24" and low_trust:
        return True, "temporal_low_trust_and_temperature_risk"
    return False, "none"


def calibrate_nominal_p99(mean, std, mask, spec, *, calibration_seeds=24,
                          window=24, max_steps=719, indoor_std=0.1,
                          outdoor_std=0.1, solar_rel_std=0.01):
    """P99 of 24-step *causal* scores on synthetic nominal reference+noise.

    Calibration never accesses the shifted environment or rollout rewards.
    All stochastic calibration streams differ from evaluation noise streams.
    """
    if calibration_seeds < 2:
        raise ValueError("At least two independent calibration streams required")
    all_scores = []
    for k in range(calibration_seeds):
        smoother = CausalMean(window)
        for step in range(min(max_steps, len(mean))):
            simulated = corrupt_obs(
                mean[step], spec, seed=1_000_000 + k, step=step,
                indoor_std=indoor_std, outdoor_std=outdoor_std,
                solar_rel_std=solar_rel_std,
            )
            score = state_score(simulated, step, mean, std, mask)
            all_scores.append(smoother.update(score))
    return float(np.quantile(np.asarray(all_scores, dtype=float), 0.99))


def evaluate_one(*, algo, schema, condition, shift_family, forecast_bias,
                 controller, policy_seed, max_steps, mean, std, mask,
                 threshold, spec, risk_margin, window,
                 indoor_std, outdoor_std, solar_rel_std):
    # Lazy imports let unit tests exercise the ablation without CityLearn/Torch.
    from citylearn.citylearn import CityLearnEnv
    from citylearn.agents.rbc import BasicRBC
    from evaluate_citylearn_guarded_v2 import (
        obs_to_array, reward_to_float, collect_metrics,
        get_completed_comfort_state, take_step,
    )
    from evaluate_citylearn_trust_aware import get_rbc_observations

    env = CityLearnEnv(str(schema), central_agent=True)
    rbc = BasicRBC(env)
    events = []
    try:
        names = env.observation_names[0]
        if len(names) != len(mean[0]):
            raise RuntimeError("Reference dimension and observation_names differ")
        # Schema-dependent locations are checked rather than hardcoding indices.
        this_spec = make_noise_specs(names)
        if any(not np.array_equal(this_spec[k], spec[k]) for k in spec):
            raise RuntimeError("Observation ordering changes between scenarios")
        action_space = env.action_space[0]
        lo = np.asarray(action_space.low, dtype=np.float32)
        hi = np.asarray(action_space.high, dtype=np.float32)
        cooling = [i for i, n in enumerate(env.action_names[0]) if n == "cooling_device"]
        if len(cooling) != len(env.buildings):
            raise RuntimeError("Expected one cooling action per building")
        reset = env.reset()
        clean = obs_to_array(reset)
        rbc_obs = get_rbc_observations(reset)
        rolling = CausalMean(window)
        reward_sum = 0.0
        n_steps = 0
        n_interventions = 0
        alarms = 0
        occupied_risk_steps = 0
        nonviolating_risk_interventions = 0
        for step in range(min(int(max_steps), len(mean))):
            # ALL controllers receive the same exogenous noise for the same
            # (policy_seed, step), including when state trajectories differ.
            noisy = corrupt_obs(
                clean, this_spec, seed=policy_seed, step=step,
                indoor_std=indoor_std, outdoor_std=outdoor_std,
                solar_rel_std=solar_rel_std, forecast_bias=forecast_bias,
            )
            if controller == "temporal_p99_24":
                instantaneous_score = state_score(noisy, step, mean, std, mask)
                temporal_score = rolling.update(instantaneous_score)
                low_trust = bool(temporal_score > threshold)
                alarms += int(low_trust)
            else:
                instantaneous_score = float("nan")
                temporal_score = float("nan")
                low_trust = False
            learned = np.asarray(algo.predict(noisy.reshape(1, -1))[0],
                                 dtype=np.float32).reshape(-1)
            action = np.clip(learned, lo, hi)
            rbc_action = np.clip(
                np.asarray(rbc.predict(rbc_obs, deterministic=True),
                           dtype=np.float32).reshape(-1), lo, hi,
            )
            if action.shape != rbc_action.shape:
                raise RuntimeError("BasicRBC and IQL action shapes differ")
            for building_index, building in enumerate(env.buildings):
                state = get_completed_comfort_state(building)
                occupied = (state is not None and state["occupant_count"] > 0)
                near = (state is not None and occupied and
                        state["indoor_temperature"] >
                        state["upper_comfort_boundary"] - risk_margin)
                if near and not state["violation"]:
                    occupied_risk_steps += 1
                intervene, reason = intervention_rule(
                    controller, state, risk_margin, low_trust=low_trust,
                )
                if not intervene:
                    continue
                index = cooling[building_index]
                prior = float(action[index])
                replacement = float(rbc_action[index])
                action[index] = replacement
                n_interventions += 1
                if reason != "hard_violation":
                    nonviolating_risk_interventions += 1
                events.append(dict(
                    seed=policy_seed, shift_family=shift_family,
                    condition=condition, controller=controller,
                    step=step, building=building_index+1, reason=reason,
                    original_cooling_action=prior,
                    fallback_cooling_action=replacement,
                    temporal_score=temporal_score,
                    low_trust=(low_trust if controller == "temporal_p99_24" else None),
                ))
            next_obs, reward, done, _ = take_step(env, np.clip(action, lo, hi))
            reward_sum += reward_to_float(reward)
            n_steps += 1
            clean = obs_to_array(next_obs)
            rbc_obs = get_rbc_observations(next_obs)
            if done:
                break
        metrics = dict(collect_metrics(env, reward_sum, n_steps))
        metrics.update(dict(
            seed=policy_seed, shift_family=shift_family,
            condition=condition, forecast_bias=float(forecast_bias),
            controller=controller, schema=str(schema),
            risk_margin_c=risk_margin, window_steps=window,
            detector_used=(controller == "temporal_p99_24"),
            noise_indoor_c=indoor_std, noise_outdoor_c=outdoor_std,
            noise_solar_relative=solar_rel_std,
            calibrated_temporal_p99=(threshold if controller == "temporal_p99_24" else float("nan")),
            low_trust_fraction=(alarms/n_steps if controller == "temporal_p99_24" else float("nan")),
            intervention_count=n_interventions,
            risk_exposure_count=occupied_risk_steps,
            preemptive_intervention_count=nonviolating_risk_interventions,
            steps=n_steps,
        ))
        if len(events) != n_interventions:
            raise AssertionError("Interventions and event count differ")
        return metrics, events
    finally:
        env.close()


def relative_change(new, old):
    return float(100 * (new/old - 1)) if abs(old) > 1e-12 else float("nan")


def reduction(new, old):
    return float(100 * (old - new)/old) if abs(old) > 1e-12 else float("nan")


def make_pairs(runs):
    out = []
    for key, group in runs.groupby(list(KEYS), sort=False):
        if len(group) != len(CONTROLLERS) or set(group.controller) != set(CONTROLLERS):
            raise AssertionError(f"Missing/duplicate controllers: {key}")
        records = group.set_index("controller")
        candidate = records.loc["temporal_p99_24"]
        for baseline in ("proactive_no_ood", "guarded"):
            old = records.loc[baseline]
            row = dict(zip(KEYS, key))
            row.update(dict(candidate="temporal_p99_24", baseline=baseline,
                combined_discomfort_reduction_pct=reduction(
                    candidate["worst_building_combined_discomfort"],
                    old["worst_building_combined_discomfort"]),
                overheating_reduction_pct=reduction(
                    candidate["worst_building_overheating_discomfort"],
                    old["worst_building_overheating_discomfort"]),
                energy_change_pct=relative_change(
                    candidate["net_electricity_consumption"],
                    old["net_electricity_consumption"]),
                reward_change=float(candidate.reward - old.reward),
                intervention_change=int(candidate.intervention_count - old.intervention_count),
                temporal_discomfort=float(candidate["worst_building_combined_discomfort"]),
                baseline_discomfort=float(old["worst_building_combined_discomfort"]),
                temporal_energy=float(candidate["net_electricity_consumption"]),
                baseline_energy=float(old["net_electricity_consumption"]),
                temporal_low_trust_fraction=float(candidate.low_trust_fraction),
            ))
            # Strict Pareto dominance: at least one metric better and neither worse.
            c = np.array([row["temporal_discomfort"], row["temporal_energy"]])
            b = np.array([row["baseline_discomfort"], row["baseline_energy"]])
            row["temporal_dominates"] = bool(np.all(c <= b) and np.any(c < b))
            row["baseline_dominates"] = bool(np.all(b <= c) and np.any(b < c))
            out.append(row)
    return pd.DataFrame(out)


def aggregate_pairs(pairs):
    cols = ("combined_discomfort_reduction_pct", "overheating_reduction_pct",
            "energy_change_pct", "reward_change", "intervention_change",
            "temporal_low_trust_fraction")
    out = []
    for key, group in pairs.groupby(["shift_family", "condition", "baseline"], sort=False):
        row = dict(zip(("shift_family", "condition", "baseline"), key))
        n = group.seed.nunique()
        if n != len(group):
            raise AssertionError(f"Duplicate policy seed in {key}")
        row["n_seeds"] = n
        row["temporal_dominates_seed_count"] = int(group.temporal_dominates.sum())
        row["baseline_dominates_seed_count"] = int(group.baseline_dominates.sum())
        for col in cols:
            x = np.asarray(group[col], dtype=float)
            row[col + "_mean"] = float(x.mean()) if np.all(np.isfinite(x)) else float("nan")
            row[col + "_ci95_halfwidth"] = (
                float(student_t.ppf(.975, n-1) * x.std(ddof=1) / np.sqrt(n))
                if n >= 2 and np.all(np.isfinite(x)) else float("nan")
            )
        out.append(row)
    return pd.DataFrame(out)


def select_scenarios(source, conditions):
    wanted = set(conditions)
    if len(wanted) != len(conditions):
        raise ValueError("Repeated condition")
    selected = []
    for family, condition, schema, bias in source:
        if condition in wanted:
            selected.append((family, condition, Path(schema), 0.0 if bias is None else float(bias)))
    if set(x[1] for x in selected) != wanted or len(selected) != len(wanted):
        raise ValueError(f"Unknown or repeated scenario: {conditions}")
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--conditions", nargs="+",
                        default=["Original", "+1C", "-25%", "-10%", "+10%", "+25%"])
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--risk-margin", type=float, default=.5)
    parser.add_argument("--calibration-seeds", type=int, default=24)
    parser.add_argument("--indoor-noise", type=float, default=.1)
    parser.add_argument("--outdoor-noise", type=float, default=.1)
    parser.add_argument("--solar-relative-noise", type=float, default=.01)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REF)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--ensemble-dir", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.window != 24:
        parser.error("This matched 24-step ablation requires --max-steps > 0 and --window 24")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Provide unique, nonnegative IQL seeds")
    if not np.isfinite(args.risk_margin) or args.risk_margin < 0:
        parser.error("--risk-margin must be finite and nonnegative")
    if any(v < 0 or not np.isfinite(v) for v in (
        args.indoor_noise, args.outdoor_noise, args.solar_relative_noise)):
        parser.error("Noise standard deviations must be finite and nonnegative")
    from citylearn.citylearn import CityLearnEnv
    from evaluate_citylearn_guarded_v2 import load_iql_model
    import evaluate_citylearn_temporal_trust_closedloop as temporal
    from evaluate_citylearn_trust_aware import ORIGINAL_SCHEMA

    source = temporal.get_scenarios()
    scenarios = select_scenarios(source, args.conditions)
    for _, _, schema, _ in scenarios:
        if not schema.is_file():
            raise FileNotFoundError(schema)
    with np.load(args.reference) as ref:
        mean = ref["time_mean"].astype(np.float64)
        std = ref["safe_time_std"].astype(np.float64)
        mask = ref["active_feature_mask"].astype(bool)
    if mean.shape != std.shape or len(mask) != mean.shape[1]:
        raise RuntimeError("Time-conditioned reference shapes are incompatible")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("OOD reference has invalid mean/std")
    nominal_env = CityLearnEnv(str(ORIGINAL_SCHEMA), central_agent=True)
    try:
        spec = make_noise_specs(nominal_env.observation_names[0])
    finally:
        nominal_env.close()
    threshold = calibrate_nominal_p99(
        mean, std, mask, spec, calibration_seeds=args.calibration_seeds,
        window=args.window, max_steps=args.max_steps,
        indoor_std=args.indoor_noise, outdoor_std=args.outdoor_noise,
        solar_rel_std=args.solar_relative_noise,
    )
    print("="*95)
    print("MATCHED TEMPORAL OOD VS NO-OOD PROACTIVE COOLING (SHARED NOISY POLICY INPUT)")
    print("="*95)
    print(f"Calibrated causal {args.window}-step P99: {threshold:.6f}")
    print(f"Noise (indoor C, outdoor C, solar relative): "
          f"{args.indoor_noise}, {args.outdoor_noise}, {args.solar_relative_noise}")
    print("Calibration: independent nominal reference+noise streams; no shifted-outcome tuning")
    print("LIMITATION: Clean simulator thermal guardrail and BasicRBC input remain oracle.")
    print("LIMITATION: New self-contained matched protocol; thresholds/RNG not necessarily "
          "identical to older shared-noise script.", flush=True)
    runs, events = [], []
    for seed in args.seeds:
        model = args.ensemble_dir / f"citylearn_iql_seed_{seed}.d3"
        if not model.is_file():
            raise FileNotFoundError(model)
        algo = load_iql_model(args.data, model)
        for family, condition, schema, forecast_bias in scenarios:
            for controller in CONTROLLERS:
                print(f"seed={seed} {family}/{condition} {controller}", flush=True)
                row, local_events = evaluate_one(
                    algo=algo, schema=schema, condition=condition,
                    shift_family=family, forecast_bias=forecast_bias,
                    controller=controller, policy_seed=seed,
                    max_steps=args.max_steps, mean=mean, std=std, mask=mask,
                    threshold=threshold, spec=spec,
                    risk_margin=args.risk_margin, window=args.window,
                    indoor_std=args.indoor_noise, outdoor_std=args.outdoor_noise,
                    solar_rel_std=args.solar_relative_noise,
                )
                runs.append(row)
                events.extend(local_events)
    run_table = pd.DataFrame(runs)
    expected = len(args.seeds)*len(scenarios)*len(CONTROLLERS)
    if len(run_table) != expected:
        raise AssertionError(f"Expected {expected} rollouts, got {len(run_table)}")
    pairs = make_pairs(run_table)
    agg = aggregate_pairs(pairs)
    root = args.output_prefix
    paths = {suffix: Path(str(root) + "_" + suffix + ".csv") for suffix in
             ("runs", "paired", "aggregate", "events")}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    run_table.to_csv(paths["runs"], index=False)
    pairs.to_csv(paths["paired"], index=False)
    agg.to_csv(paths["aggregate"], index=False)
    pd.DataFrame(events).to_csv(paths["events"], index=False)
    manifest = Path(str(root) + "_config.json")
    manifest.write_text(json.dumps(dict(
        experiment="matched_temporal_vs_proactive_shared_noisy_observation",
        policy_seeds=args.seeds, conditions=args.conditions, steps=args.max_steps,
        window=args.window, risk_margin=args.risk_margin,
        calibration_seeds=args.calibration_seeds, threshold=threshold,
        noise_indoor_c=args.indoor_noise, noise_outdoor_c=args.outdoor_noise,
        noise_solar_relative=args.solar_relative_noise,
        reference=str(args.reference), ensemble_dir=str(args.ensemble_dir),
        calibration="nominal_reference_plus_independent_synthetic_noise",
        detector_input="same_noisy_observation_as_IQL",
        fallback_and_guardrail="clean_simulator_oracle",
        forecast_shift="multiplicative_bias_to_six_solar_forecast_observation_features",
    ), indent=2))
    print("\n"+"="*95)
    print("TEMPORAL OOD VS MATCHED NON-OOD HEURISTIC — PAIRED ACROSS POLICIES")
    print("="*95)
    cols = ("condition", "n_seeds", "temporal_low_trust_fraction_mean",
            "combined_discomfort_reduction_pct_mean",
            "combined_discomfort_reduction_pct_ci95_halfwidth",
            "energy_change_pct_mean", "energy_change_pct_ci95_halfwidth",
            "intervention_change_mean", "temporal_dominates_seed_count",
            "baseline_dominates_seed_count")
    print(agg.loc[agg.baseline == "proactive_no_ood", cols].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    nominal_rows = run_table.loc[(run_table.shift_family == "nominal") &
                                 (run_table.controller == "temporal_p99_24")]
    if not nominal_rows.empty:
        nominal_alert = float(nominal_rows.low_trust_fraction.mean())
        print(f"Nominal mean alarm fraction (measured in rollout): {nominal_alert:.2%}")
        if nominal_alert > .05:
            print("WARNING: Nominal alarm fraction >5%; calibration may not match "
                  "the actual nominal policy-state distribution. Do not claim nominal "
                  "1% false-positive control.")
    print("Positive comfort reduction = temporal is MORE comfortable; "
          "negative energy change = temporal uses LESS electricity.")
    print("Intervals are unadjusted 95% paired Student-t intervals on 5 policy seeds.")
    print("Outputs:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"  config: {manifest}")


if __name__ == "__main__":
    main()
