"""Replicate frozen PPO comparisons on paired, held-out simulator scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_generation_policy_benchmark import (
    PPO,
    _choose_action,
    build_scenarios,
    load_reward_weights,
    train_ppo,
)
from run_generation_shift_benchmark import PPO_POLICY, PROFILES, RULES, stress_scenarios
from framework.rl.safe_generation_env import GenerationAction, SafeGenerationEnv


HOLDOUT_SEEDS = (20261128, 20261129, 20261130)
TRAINING_SEEDS = (110, 111, 112, 113, 114, 115)
BOOTSTRAP_REPLICATES = 2000


class ProjectedTrainingEnv(SafeGenerationEnv):
    """Train with the same projected actions and immediate stop as revision PPO."""

    def step(self, action):
        executed = GenerationAction.ACCEPT if self.safe_to_accept else self.project_safe_action(action)
        return super().step(executed)


def build_conditions(episodes, holdout_seeds):
    standard = [build_scenarios(seed, episodes) for seed in holdout_seeds]
    conditions = {
        "standard_six_rounds": (6, 6, standard),
        "standard_four_rounds": (4, 4, standard),
        "four_rounds_fixed_observation": (4, 6, standard),
    }
    for index, (name, profile) in enumerate(PROFILES.items()):
        batches = [stress_scenarios(profile, seed + 100 * (index + 1), episodes) for seed in holdout_seeds]
        conditions[name] = (6, 6, batches)
    return conditions


def outcomes(policy, model, scenarios, max_iterations, observation_horizon):
    env = SafeGenerationEnv({"max_iterations": max_iterations})
    result = []
    for scenario in scenarios:
        obs, _ = env.reset(seed=scenario["transition_seed"], options={"state": scenario["state"]})
        for step in range(1, max_iterations + 1):
            # Hold the training-time normalization fixed in the budget-only check.
            obs[0] = min(env.iteration / observation_horizon, 1.0)
            if step == 1 and policy == PPO_POLICY and not env.safe_to_accept:
                first_proposal = _choose_action("raw_ppo", env, obs, step, model)
                action = env.project_safe_action(first_proposal)
            else:
                action = _choose_action(policy, env, obs, step, model)
                if step == 1:
                    first_proposal = action
            if step == 1:
                first_action = action
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                result.append((info["accepted"], info["accumulated_cost"], first_action,
                               info["unsafe_accept"], first_proposal))
                break
        else:
            raise RuntimeError("Simulation did not terminate within its round cap")
    env.close()
    return np.asarray(result, dtype=np.float64)


def summarize(values, batch_sizes):
    batches = np.split(values, np.cumsum(batch_sizes)[:-1], axis=1)
    return {
        "accept_pct": float(values[:, :, 0].mean() * 100),
        "avg_sim_cost": float(values[:, :, 1].mean()),
        "unsafe_accepts": int(values[:, :, 3].sum()),
        "accept_pct_by_training_seed": (values[:, :, 0].mean(axis=1) * 100).tolist(),
        "accept_pct_by_holdout_batch": [float(batch[:, :, 0].mean() * 100) for batch in batches],
    }


def paired_comparison(ppo, rule, batch_sizes):
    diff = ppo[:, :, :2] - rule[:, :2]
    diff[:, :, 0] *= 100
    rng = np.random.default_rng(20261127)
    models, scenarios, _ = diff.shape
    estimates = np.empty((BOOTSTRAP_REPLICATES, 2))
    batch_boundaries = np.cumsum([0, *batch_sizes])
    for i in range(BOOTSTRAP_REPLICATES):
        checkpoint_sample = rng.integers(0, models, size=models)
        scenario_sample = np.concatenate([
            rng.integers(start, end, size=end - start)
            for start, end in zip(batch_boundaries, batch_boundaries[1:])
        ])
        if len(scenario_sample) != scenarios:
            raise RuntimeError("Holdout batch sizes did not match the simulation outcomes")
        estimates[i] = diff[checkpoint_sample[:, None], scenario_sample].mean(axis=(0, 1))
    mean = diff.mean(axis=(0, 1))
    intervals = np.quantile(estimates, [0.025, 0.975], axis=0)
    disagreements = ppo[:, :, 2] != rule[:, 2]
    projected = ppo[:, :, 2] != ppo[:, :, 4]
    return {
        "accept_delta_pp": float(mean[0]),
        "accept_delta_95_ci": intervals[:, 0].tolist(),
        "avg_sim_cost_delta": float(mean[1]),
        "sim_cost_delta_95_ci": intervals[:, 1].tolist(),
        "accept_delta_pp_by_checkpoint": diff[:, :, 0].mean(axis=1).tolist(),
        "accept_delta_pp_by_holdout_batch": [
            float(diff[:, start:end, 0].mean()) for start, end in zip(batch_boundaries, batch_boundaries[1:])
        ],
        "first_action_disagreement_pct": float(disagreements.mean() * 100),
        "first_action_disagreements": int(disagreements.sum()),
        "first_action_disagreements_with_projection": int((disagreements & projected).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--train-fresh", action="store_true")
    parser.add_argument("--train-short-horizon", action="store_true", help="Compare raw and projected four-round training")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--timesteps", type=int, default=8192)
    parser.add_argument("--episodes-per-batch", type=int, default=300)
    parser.add_argument("--holdout-seeds", nargs=3, type=int, default=HOLDOUT_SEEDS)
    args = parser.parse_args()
    if not (args.checkpoints or args.train_fresh or args.train_short_horizon):
        parser.error("Supply frozen checkpoints or select a training mode")
    if args.episodes_per_batch < 1 or args.timesteps < 1:
        parser.error("Simulation episodes and training steps must be positive")
    if args.weights and not args.train_fresh:
        parser.error("--weights requires --train-fresh")
    if len(set(args.holdout_seeds)) != 3:
        parser.error("Holdout seeds must be distinct")

    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    models = {"historical_ppo": [(str(path), PPO.load(path, device="cpu")) for path in args.checkpoints]}
    training = {}
    if args.train_fresh:
        training["fresh_manual_ppo"] = (None, None)
        if args.weights:
            training["fresh_optuna_ppo"] = (load_reward_weights(args.weights), None)
    if args.train_short_horizon:
        training["short_raw_training"] = (None, SafeGenerationEnv)
        training["short_projected_training"] = (None, ProjectedTrainingEnv)
    for name, (weights, env_class) in training.items():
        models[name] = []
        for seed in TRAINING_SEEDS:
            checkpoint = args.output.parent / f"{name}_{seed}.zip"
            env = env_class({"max_iterations": 4}) if env_class else None
            model, elapsed = train_ppo(seed=seed, timesteps=args.timesteps, reward_weights=weights, env=env)
            model.save(checkpoint)
            models[name].append((str(checkpoint), model))
            print(f"trained {name} seed={seed} seconds={elapsed:.1f}", flush=True)

    groups = {name: checkpoints for name, checkpoints in models.items() if checkpoints}
    report = {
        "scope": "paired simulated Creator–Auditor quality-state evaluation; no real LLM calls",
        "primary": "acceptance in the standard four-round condition, specified from the earlier stress result",
        "secondary": "six-round standard, four rounds with training-time observation normalization, all three previously specified stress profiles; simulated cost",
        "holdout_seeds": args.holdout_seeds,
        "training_seeds": TRAINING_SEEDS if training else [],
        "episodes_per_batch": args.episodes_per_batch,
        "training_timesteps_requested": args.timesteps if training else None,
        "optuna_weights": str(args.weights) if args.weights else None,
        "checkpoints": {name: [path for path, _ in checkpoints] for name, checkpoints in groups.items()},
        "intervals": "paired percentile bootstrap stratified by holdout batch, resampling checkpoints and cases; pointwise, conditional on simulator",
        "conditions": {},
    }
    for name, (limit, observation_horizon, batches) in build_conditions(args.episodes_per_batch, args.holdout_seeds).items():
        batch_sizes = [len(batch) for batch in batches]
        scenarios = [scenario for batch in batches for scenario in batch]
        rules = {rule: outcomes(rule, None, scenarios, limit, observation_horizon) for rule in RULES}
        entry = {
            "round_limit": limit,
            "observation_horizon": observation_horizon,
            "scenario_count": len(scenarios),
            "rules": {rule: summarize(rows[None, :, :], batch_sizes) for rule, rows in rules.items()},
            "groups": {},
        }
        for group, checkpoints in groups.items():
            ppo = np.stack([outcomes(PPO_POLICY, model, scenarios, limit, observation_horizon)
                            for _, model in checkpoints])
            entry["groups"][group] = {
                **summarize(ppo, batch_sizes),
                "comparisons": {rule: paired_comparison(ppo, rows, batch_sizes) for rule, rows in rules.items()},
            }
        report["conditions"][name] = entry
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(name, {rule: round(row["accept_pct"], 2) for rule, row in entry["rules"].items()},
              {group: round(row["accept_pct"], 2) for group, row in entry["groups"].items()}, flush=True)


if __name__ == "__main__":
    main()
