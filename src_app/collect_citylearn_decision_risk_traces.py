#!/usr/bin/env python3
"""Collect factual CityLearn IQL decision -> subsequent-comfort examples.

Place at: src_app/collect_citylearn_decision_risk_traces.py

This is data collection, NOT a risk predictor, intervention improvement, or
counterfactual estimation. It records *every* decision, including non-events,
and the next available completed comfort state after the applied action.

The offline 30-episode nominal dataset has only one distinct observation
trajectory. These simulations share environment/weather trajectories; policy
seeds and independent sensor-noise draws do NOT imply independent weather.

Example:
 PYTHONPATH="$PWD/external/CityLearn:$PWD/src_app" \
   python src_app/collect_citylearn_decision_risk_traces.py \
   --seeds 0 --conditions Original +1C --max-steps 96 \
   --output-prefix /tmp/citylearn_risk_trace_smoke

Inputs allowed at decision time are prefixed ``decision_`` and ``obs_`` and
``proposed_``. Inputs prefixed ``post_`` and ``outcome_`` MUST NOT be used
as features: these are labels / future measurements.

The thermal guardrail is oracle-assisted (clean simulator completed state).
Do not describe this as a deployable sensor-only controller.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CITYLEARN_ROOT = ROOT / "external" / "CityLearn"
SRC_APP = ROOT / "src_app"
for directory in (CITYLEARN_ROOT, SRC_APP):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

DEFAULT_DATA = ROOT / "data" / "citylearn_logged_multi.npz"
DEFAULT_ENSEMBLE = ROOT / "results" / "trust_ensemble"
DEFAULT_OUTPUT = ROOT / "results" / "citylearn_decision_risk_traces"
CONTROLLERS = ("iql", "guarded", "proactive_no_ood")


def select_scenarios(scenarios, conditions):
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError("Provide distinct scenario conditions")
    chosen = [s for s in scenarios if s[1] in set(conditions)]
    if len(chosen) != len(conditions) or {s[1] for s in chosen} != set(conditions):
        raise ValueError(f"Scenario names missing or duplicated: {conditions}")
    return [
        (str(family), str(condition), Path(schema), 0.0 if bias is None else float(bias))
        for family, condition, schema, bias in chosen
    ]


def feature_index_map(observation_names):
    """Use observation names from the actual env, never guessed fixed indices."""
    solar = np.asarray(
        [i for i, n in enumerate(observation_names)
         if "solar_irradiance_predicted" in n], dtype=np.int64
    )
    indoor = np.asarray(
        [i for i, n in enumerate(observation_names)
         if n == "indoor_dry_bulb_temperature"], dtype=np.int64
    )
    outdoor = np.asarray(
        [i for i, n in enumerate(observation_names)
         if n == "outdoor_dry_bulb_temperature"], dtype=np.int64
    )
    if len(solar) != 6 or len(indoor) < 1 or len(outdoor) < 1:
        raise RuntimeError(
            "Unexpected CityLearn observation layout: "
            f"solar={len(solar)}, indoor={len(indoor)}, outdoor={len(outdoor)}"
        )
    return {"solar": solar, "indoor": indoor, "outdoor": outdoor}


def noisy_obs(clean, index, *, policy_seed, step, indoor_noise, outdoor_noise,
              solar_relative_noise, forecast_bias):
    """Deterministic exogenous noise, paired by policy seed and time step.

    We never use this noise to claim environment diversity. Solar bias alters
    only predicted-irradiance observation features, not the simulator weather.
    """
    x = np.asarray(clean, dtype=np.float32).reshape(-1).copy()
    x[index["solar"]] *= 1.0 + float(forecast_bias)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(policy_seed), int(step), 31057])
    )
    x[index["indoor"]] += rng.normal(0, indoor_noise, len(index["indoor"]))
    x[index["outdoor"]] += rng.normal(0, outdoor_noise, len(index["outdoor"]))
    x[index["solar"]] *= 1.0 + rng.normal(
        0, solar_relative_noise, len(index["solar"])
    )
    return x


def state_fields(state, prefix):
    """State is derived from the latest *completed* simulator step only."""
    fields = (
        "completed_index", "indoor_temperature", "cooling_setpoint",
        "comfort_band", "upper_comfort_boundary", "occupant_count",
    )
    out = {prefix + key: (float(state[key]) if state is not None else np.nan)
           for key in fields}
    if state is None:
        out.update({prefix + "occupied": np.nan,
                    prefix + "overheated": np.nan,
                    prefix + "overcooled": np.nan,
                    prefix + "combined_violation": np.nan,
                    prefix + "distance_to_upper_c": np.nan})
        return out
    occupied = float(state["occupant_count"]) > 0
    indoor = float(state["indoor_temperature"])
    setpoint = float(state["cooling_setpoint"])
    band = float(state["comfort_band"])
    upper = float(state["upper_comfort_boundary"])
    out.update({
        prefix + "occupied": int(occupied),
        prefix + "overheated": int(occupied and indoor > upper),
        prefix + "overcooled": int(occupied and indoor < setpoint - band),
        prefix + "combined_violation": int(
            occupied and (indoor > upper or indoor < setpoint-band)
        ),
        prefix + "distance_to_upper_c": float(upper-indoor),
    })
    return out


def should_intervene(controller, state, risk_margin):
    """No OOD signal is used in this diagnostic trace collector."""
    if controller not in CONTROLLERS:
        raise ValueError(controller)
    if state is None or controller == "iql":
        return False, "none"
    if bool(state["violation"]):
        return True, "hard_violation"
    near = (float(state["occupant_count"]) > 0 and
            float(state["indoor_temperature"]) >
            float(state["upper_comfort_boundary"]) - risk_margin)
    if controller == "proactive_no_ood" and near:
        return True, "near_upper_no_ood"
    return False, "none"


def safe_label(pre, post):
    """Only label actual observed advancement, never a fabricated next state."""
    if post is None:
        return {"outcome_next_completed_available": 0,
                "outcome_next_overheated": np.nan,
                "outcome_next_combined_violation": np.nan,
                "outcome_state_advanced": 0}
    post_fields = state_fields(post, "post_")
    advanced = (pre is None or
                int(post["completed_index"]) > int(pre["completed_index"]))
    if not advanced:
        return {"outcome_next_completed_available": 0,
                "outcome_next_overheated": np.nan,
                "outcome_next_combined_violation": np.nan,
                "outcome_state_advanced": 0}
    return {"outcome_next_completed_available": 1,
            "outcome_next_overheated": post_fields["post_overheated"],
            "outcome_next_combined_violation": post_fields["post_combined_violation"],
            "outcome_state_advanced": 1}


def collect_one(*, model, policy_seed, schema, family, condition, bias,
                controller, steps, risk_margin, indoor_noise, outdoor_noise,
                solar_relative_noise):
    from citylearn.citylearn import CityLearnEnv
    from citylearn.agents.rbc import BasicRBC
    from evaluate_citylearn_guarded_v2 import (
        obs_to_array, reward_to_float, get_completed_comfort_state,
        collect_metrics, take_step,
    )
    from evaluate_citylearn_trust_aware import get_rbc_observations

    env = CityLearnEnv(str(schema), central_agent=True)
    rbc = BasicRBC(env)
    records = []
    try:
        names = list(env.observation_names[0])
        indices = feature_index_map(names)
        cooling = [i for i, n in enumerate(env.action_names[0])
                   if n == "cooling_device"]
        if len(cooling) != len(env.buildings):
            raise RuntimeError("Expected one cooling action per building")
        space = env.action_space[0]
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        observation = env.reset()
        clean = obs_to_array(observation)
        if clean.size != len(names):
            raise RuntimeError("Observation length != observation_names length")
        reward_sum = 0.0
        n = 0
        intervention_count = 0
        for step in range(steps):
            x = noisy_obs(
                clean, indices, policy_seed=policy_seed, step=step,
                indoor_noise=indoor_noise, outdoor_noise=outdoor_noise,
                solar_relative_noise=solar_relative_noise, forecast_bias=bias,
            )
            proposed = np.asarray(model.predict(x.reshape(1, -1))[0],
                                  dtype=np.float32).reshape(-1)
            proposed = np.clip(proposed, low, high)
            applied = proposed.copy()
            if applied.size != len(low):
                raise RuntimeError("Policy action dimension mismatch")
            pre_states = [get_completed_comfort_state(b) for b in env.buildings]
            interventions = [should_intervene(controller, state, risk_margin)
                             for state in pre_states]
            if any(flag for flag, _ in interventions):
                rbc_action = np.asarray(
                    rbc.predict(get_rbc_observations(observation), deterministic=True),
                    dtype=np.float32,
                ).reshape(-1)
                if rbc_action.shape != proposed.shape:
                    raise RuntimeError("RBC action shape mismatch")
                rbc_action = np.clip(rbc_action, low, high)
                for b_index, (trigger, _) in enumerate(interventions):
                    if trigger:
                        applied[cooling[b_index]] = rbc_action[cooling[b_index]]
                        intervention_count += 1

            # Snapshot all decision-time data BEFORE env.step.
            pending = []
            for b_index, state in enumerate(pre_states):
                cooling_idx = cooling[b_index]
                row = dict(
                    policy_seed=int(policy_seed), scenario_family=family,
                    scenario_condition=condition, solar_forecast_bias=float(bias),
                    controller=controller, step=int(step),
                    building=int(b_index + 1),
                    decision_thermal_state_available=int(state is not None),
                    decision_intervened=int(interventions[b_index][0]),
                    decision_reason=interventions[b_index][1],
                    decision_risk_margin_c=float(risk_margin),
                    proposed_cooling_action=float(proposed[cooling_idx]),
                    executed_cooling_action=float(applied[cooling_idx]),
                    decision_cooling_action_dimension=int(cooling_idx),
                )
                row.update(state_fields(state, "decision_"))
                row.update({f"obs_{j:02d}": float(v) for j, v in enumerate(x)})
                # Record complete vectors to support later action-aware analysis.
                row.update({f"proposed_action_{j:02d}": float(v)
                            for j, v in enumerate(proposed)})
                row.update({f"executed_action_{j:02d}": float(v)
                            for j, v in enumerate(applied)})
                pending.append(row)

            observation, reward, done, _info = take_step(env, applied)
            reward_value = reward_to_float(reward)
            reward_sum += reward_value
            n += 1
            post_states = [get_completed_comfort_state(b) for b in env.buildings]
            for b_index, row in enumerate(pending):
                row.update(state_fields(post_states[b_index], "post_"))
                row.update(safe_label(pre_states[b_index], post_states[b_index]))
                row["outcome_reward_district"] = reward_value
                # Do not treat simultaneous buildings as independent episodes.
                row["trajectory_id"] = (
                    f"{family}:{condition}:policy{policy_seed}:{controller}"
                )
                row["outcome_attribution_caveat"] = (
                    "Factual post-step completed state under executed JOINT action; "
                    "not a counterfactual or isolated cooling-action effect"
                )
                records.append(row)
            clean = obs_to_array(observation)
            if done:
                break

        summary = dict(collect_metrics(env, reward_sum, n))
        summary.update(policy_seed=policy_seed, scenario_family=family,
                       scenario_condition=condition, solar_forecast_bias=bias,
                       controller=controller, intervention_count=intervention_count,
                       collected_rows=len(records), building_count=len(env.buildings))
        if len(records) != n * len(env.buildings):
            raise AssertionError("Missing nonintervention decision rows")
        return records, summary
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--conditions", nargs="+", default=["Original", "+1C"])
    parser.add_argument("--controllers", nargs="+", default=["iql", "proactive_no_ood"],
                        choices=CONTROLLERS)
    parser.add_argument("--max-steps", type=int, default=719)
    parser.add_argument("--risk-margin", type=float, default=.5)
    parser.add_argument("--indoor-noise", type=float, default=.1)
    parser.add_argument("--outdoor-noise", type=float, default=.1)
    parser.add_argument("--solar-relative-noise", type=float, default=.01)
    parser.add_argument("--ensemble-dir", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--conditions-csv",
        type=str,
        default=None,
        help="Comma-separated scenario names, including negative shifts",
    )

    args = parser.parse_args(argv)

    if args.conditions_csv is not None:
        args.conditions = [
            name.strip()
            for name in args.conditions_csv.split(",")
        ]
        if not args.conditions or any(not name for name in args.conditions):
            parser.error("--conditions-csv requires nonempty scenario names")
    if args.max_steps < 1 or args.max_steps > 719:
        parser.error("--max-steps must be between 1 and 719")
    if not args.seeds or min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must be unique nonnegative integers")
    if len(args.controllers) != len(set(args.controllers)):
        parser.error("--controllers must be unique")
    if (not np.isfinite(args.risk_margin) or args.risk_margin < 0 or
            any(not np.isfinite(x) or x < 0 for x in
                (args.indoor_noise, args.outdoor_noise, args.solar_relative_noise))):
        parser.error("Noise and risk margin must be finite and nonnegative")

    import evaluate_citylearn_temporal_trust_closedloop as temporal
    from evaluate_citylearn_guarded_v2 import load_iql_model
    scenarios = select_scenarios(temporal.get_scenarios(), args.conditions)
    for _, _, path, _ in scenarios:
        if not path.is_file():
            raise FileNotFoundError(path)
    records, summaries = [], []
    for policy_seed in args.seeds:
        model_file = args.ensemble_dir / f"citylearn_iql_seed_{policy_seed}.d3"
        if not model_file.is_file():
            raise FileNotFoundError(model_file)
        policy = load_iql_model(args.data, model_file)
        for family, condition, schema, bias in scenarios:
            for controller in args.controllers:
                print(f"policy={policy_seed} {family}/{condition} {controller}", flush=True)
                rows, report = collect_one(
                    model=policy, policy_seed=policy_seed, schema=schema,
                    family=family, condition=condition, bias=bias,
                    controller=controller, steps=args.max_steps,
                    risk_margin=args.risk_margin,
                    indoor_noise=args.indoor_noise,
                    outdoor_noise=args.outdoor_noise,
                    solar_relative_noise=args.solar_relative_noise,
                )
                records.extend(rows)
                summaries.append(report)
    if not records:
        raise RuntimeError("No decision rows collected")
    frame = pd.DataFrame(records)
    frame.sort_values(["policy_seed", "scenario_condition", "controller", "step", "building"],
                      kind="mergesort", inplace=True)
    duplicates = frame.duplicated(["policy_seed", "scenario_condition", "controller", "step", "building"])
    if bool(duplicates.any()):
        raise AssertionError("Duplicate decision identifiers")
    p = args.output_prefix
    p.parent.mkdir(parents=True, exist_ok=True)
    paths = dict(decisions=Path(str(p) + "_decisions.csv"),
                 runs=Path(str(p) + "_runs.csv"),
                 config=Path(str(p) + "_config.json"))
    frame.to_csv(paths["decisions"], index=False)
    pd.DataFrame(summaries).to_csv(paths["runs"], index=False)
    metadata = dict(purpose="factual_decision_outcome_trace_only",
                    policy_seeds=args.seeds, conditions=args.conditions,
                    controllers=args.controllers, max_steps=args.max_steps,
                    risk_margin_c=args.risk_margin, noise_indoor_c=args.indoor_noise,
                    noise_outdoor_c=args.outdoor_noise,
                    noise_solar_rel=args.solar_relative_noise,
                    row_count=len(frame),
                    labeled_next_completed=int(frame.outcome_next_completed_available.sum()),
                    overheat_labels=int(frame.outcome_next_overheated.eq(1).sum()),
                    combined_discomfort_labels=int(frame.outcome_next_combined_violation.eq(1).sum()),
                    duplicate_nominal_offline_episodes=29,
                    environment_independence="not_established_same_weather_trajectory",
                    labels="post_step_completed_state_under_executed_joint_action",
                    causal_effect_claim="none; no counterfactual fallback outcome",
                    oracle_assisted="yes: completed simulator thermal state, RBC fallback")
    paths["config"].write_text(json.dumps(metadata, indent=2))
    print("\nCOLLECTION SUMMARY")
    print(f"Decision rows: {len(frame)}")
    print(f"Labeled next-completed-state rows: {metadata['labeled_next_completed']}")
    print(f"Observed next-step overheating labels: {metadata['overheat_labels']}")
    print(f"Observed next-step combined-violation labels: {metadata['combined_discomfort_labels']}")
    print("NOTE: labels are observed after the JOINT executed action; no counterfactuals.")
    print("NOTE: policy seeds/conditions do not establish independent weather episodes.")
    print("Files:")
    for key, value in paths.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
