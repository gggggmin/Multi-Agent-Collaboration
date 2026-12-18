"""Evaluate frozen PPO and shared-gate rules on held-out simulator stress slices."""

import argparse
import json
import random
from pathlib import Path

from run_generation_policy_benchmark import PPO, _aggregate, build_scenarios, evaluate_policy


# Inclusive count ranges, continuous coverage and evidence ranges.
PROFILES = {
    "low_evidence": ((1, 3), (1, 5), (0, 2), (0.60, 0.95), (0.05, 0.40)),
    "low_coverage": ((0, 0), (2, 6), (0, 0), (0.15, 0.45), (0.70, 0.95)),
    "concurrent_blockers": ((3, 5), (3, 6), (2, 5), (0.55, 0.80), (0.35, 0.65)),
}
RULES = ("audit_threshold_rule", "defects_first_rule")
PPO_POLICY = "revision_ppo"


def stress_scenarios(profile, seed, count):
    errors, warnings, hallucinations, coverage, evidence = profile
    rng = random.Random(seed)
    return [
        {
            "transition_seed": seed * 100_000 + index,
            "state": {
                "num_errors": rng.randint(*errors),
                "num_warnings": rng.randint(*warnings),
                "num_hallucinations": rng.randint(*hallucinations),
                "coverage": rng.uniform(*coverage),
                "evidence_consistency": rng.uniform(*evidence),
            },
        }
        for index in range(count)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--episodes", default=500, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use at least one episode per slice")

    models = [PPO.load(path, device="cpu") for path in args.checkpoints]
    standard = build_scenarios(20261125, args.episodes)
    conditions = {"new_standard_seed": (standard, 6), "four_round_cap": (standard, 4)}
    for index, (name, profile) in enumerate(PROFILES.items()):
        conditions[name] = (stress_scenarios(profile, 20261124 + index, args.episodes), 6)

    report = {
        "evaluation": "held-out simulator initial-state and round-limit stress tests",
        "limitations": "Reuses simulator transition dynamics. The profiles are not empirical LLM or requirement distributions.",
        "checkpoints": [str(path) for path in args.checkpoints],
        "episodes_per_condition": args.episodes,
        "stress_ranges": PROFILES,
        "conditions": {},
    }
    for name, (scenarios, max_iterations) in conditions.items():
        rules = {rule: evaluate_policy(rule, None, scenarios, max_iterations=max_iterations) for rule in RULES}
        ppo = [evaluate_policy(PPO_POLICY, model, scenarios, max_iterations=max_iterations) for model in models]
        aggregate = {rule: _aggregate([row]) for rule, row in rules.items()}
        aggregate[PPO_POLICY] = _aggregate(ppo)
        report["conditions"][name] = {
            "max_iterations": max_iterations,
            "aggregate": aggregate,
            "rules": rules,
            "ppo_by_checkpoint": ppo,
        }
        print(name, [(policy, metrics["accept_rate_pct"]["mean"], metrics["avg_cost"]["mean"])
                     for policy, metrics in aggregate.items()])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
