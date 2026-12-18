"""Compare verification-first LinUCB with rules at matched simulated cost."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from run_healing_strategy_benchmark import (
    CATEGORIES,
    COSTS,
    STRATEGIES,
    AlwaysLLMPolicy,
    FixedRulePolicy,
    HealingContextEncoder,
    LinUCBPolicy,
    build_fault_sequence,
)


WEIGHTS = (0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.2)


def verified(event, strategy):
    outcome = event.outcomes[strategy]
    return outcome["success"] and outcome["regression_passed"]


def evaluate(select, events):
    actions = [(event, select(event)) for event in events]
    return {
        "valid_pct": 100 * mean(verified(event, strategy) for event, strategy in actions),
        "cost": mean(COSTS[strategy] for _, strategy in actions),
        "llm_pct": 100 * mean(strategy == "llm_rewrite" for _, strategy in actions),
    }


def aggregate(rows):
    return {
        metric: {"mean": mean(r[metric] for r in rows), "std": pstdev(r[metric] for r in rows)}
        for metric in rows[0]
    }


def rule_at_budget(points, budget):
    # A random mixture of two policies interpolates their expected cost and yield.
    achievable = [valid for cost, valid in points if cost <= budget]
    for low_cost, low_valid in points:
        for high_cost, high_valid in points:
            if low_cost < budget < high_cost:
                fraction = (budget - low_cost) / (high_cost - low_cost)
                achievable.append(low_valid + fraction * (high_valid - low_valid))
    return max(achievable) if achievable else None


def train_and_test(seeds, sample_count):
    encoder = HealingContextEncoder()
    baseline = {"fixed_rule": [], "always_llm": [], "fallback": []}
    rule_rows = {weight: [] for weight in WEIGHTS}
    bandit_rows = {weight: [] for weight in WEIGHTS}
    for seed in range(seeds):
        training = build_fault_sequence(11000 + seed, sample_count, encoder)
        holdout = build_fault_sequence(21000 + seed, sample_count, encoder)
        group = {category: [e for e in training if e.context["error_category"] == category]
                 for category in CATEGORIES}
        rates = {
            category: {arm: mean(verified(e, arm) for e in events) if events else 0
                       for arm in STRATEGIES}
            for category, events in group.items()
        }
        baseline["fixed_rule"].append(evaluate(FixedRulePolicy().select, holdout))
        baseline["always_llm"].append(evaluate(AlwaysLLMPolicy().select, holdout))
        baseline["fallback"].append(evaluate(lambda event: "fallback", holdout))
        for weight in WEIGHTS:
            mapping = {
                category: max(COSTS, key=lambda arm: rate[arm] - weight * COSTS[arm])
                for category, rate in rates.items()
            }
            rule_rows[weight].append(evaluate(lambda e: mapping[e.context["error_category"]], holdout))

            model = LinUCBPolicy(encoder.dimension)
            for event in training:
                arm = model.select(event)
                reward = float(verified(event, arm)) - weight * COSTS[arm]
                model.update(event, arm, reward, verified(event, arm))
            model.bandit.alpha = 0.0
            bandit_rows[weight].append(evaluate(model.select, holdout))
        print(f"Finished training and holdout for seed {seed}", flush=True)
    return baseline, rule_rows, bandit_rows


def plot(report, measured, path):
    fig, (sim, browser) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    rule_points = report["rule_points"]
    grid = [i / 1000 for i in range(30, 901)]
    sim.plot(grid, [rule_at_budget(rule_points, budget) for budget in grid], color="#486583",
             label="Best rule mixture")
    fixed = report["baseline"]["fixed_rule"]
    sim.scatter(fixed["cost"]["mean"], fixed["valid_pct"]["mean"], marker="D", color="#486583",
                label="Fixed rule")
    for weight, row in report["linucb"].items():
        x, y = row["cost"]["mean"], row["valid_pct"]["mean"]
        sim.scatter(x, y, color="#9b3027", label="LinUCB weights" if float(weight) == 0 else None)
    sim.set(xlabel="Average normalized cost per fault", ylabel="Verified repair rate (%)",
            title="A  ·  Simulated holdout")
    sim.legend(frameon=False, loc="lower right", fontsize=8)
    for policy, marker, color, label in (
        ("fifo", "o", "#486583", "Prioritize by arrival"),
        ("budgeted_linucb", "+", "#9b3027", "LinUCB"),
    ):
        rows = [r for r in measured["summary"] if r["policy"] == policy]
        browser.plot([r["mean_recorded_llm_tokens"] for r in rows],
                     [r["mean_valid_repairs"] / measured["replay_faults"] * 100 for r in rows],
                     marker=marker, color=color, linewidth=1, label=label)
    system_names = " / ".join(measured["replay_systems"])
    browser.set(xlabel="Recorded model tokens per replay", ylabel="Verified repair rate (%)",
                title=f"B  ·  {system_names} browser outcome replay", ylim=(0, 104))
    browser.legend(frameon=False, loc="lower right", fontsize=8)
    for ax in (sim, browser):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.20)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--samples", type=int, default=3000, help="Faults per train and per holdout")
    parser.add_argument("--browser-replay", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seeds, args.samples) < 1:
        parser.error("Seed and sample counts must be positive")

    baseline, rules, bandits = train_and_test(args.seeds, args.samples)
    report = {
        "metric": "target success AND regression passed, divided by all faults",
        "reward": "verified repair indicator minus cost weight times assigned strategy cost",
        "limitations": "Panel A uses simulated outcomes and normalized costs. Panel B replays previously recorded tokens.",
        "samples_per_split_per_seed": args.samples,
        "seeds": args.seeds,
        "baseline": {k: aggregate(v) for k, v in baseline.items()},
        "rule": {k: aggregate(v) for k, v in rules.items()},
        "linucb": {k: aggregate(v) for k, v in bandits.items()},
        "per_seed": {"baseline": baseline, "rule": rules, "linucb": bandits},
    }
    rule_points = sorted({(r["cost"]["mean"], r["valid_pct"]["mean"])
                          for family in (report["baseline"], report["rule"]) for r in family.values()})
    report["rule_points"] = rule_points
    for row in report["linucb"].values():
        match = rule_at_budget(rule_points, row["cost"]["mean"])
        row["matched_rule_valid_pct"] = match
        row["matched_rule_gap_pp"] = row["valid_pct"]["mean"] - match if match is not None else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    measured = json.loads(args.browser_replay.read_text(encoding="utf-8"))
    plot(report, measured, args.output_dir / "healing_cost_frontier.png")


if __name__ == "__main__":
    main()
