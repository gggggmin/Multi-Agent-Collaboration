"""可信验收 + 预算感知/迁移调度：受控模拟研究与真实回放。

创新二的假设（预先登记见 docs/research/创新二_实验预先登记.md）：
  H1  只看"目标复测变绿"会把删断言的虚假修复计为成功；可信验收可消除这一偏差。
  H2  同预算下，预算感知 + 故障间迁移调度的有效修复数 ≥ 原版 LinUCB ≥ FIFO。
  H3  在模型修复成功率与故障家族无关的场景（负对照），迁移不应带来增益。

两种模式：
  simulate  生成含家族结构的合成故障集（明确是模拟，用于机制检验与消融）
  replay    读取 run_budgeted_browser_healing.py 产出的真实 results.json 回放

用法：
    python experiments/run_healing_scheduler_study.py simulate --seeds 200
    python experiments/run_healing_scheduler_study.py replay --results artifacts/experiments/budgeted_healing_20261122/results.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR  # noqa: E402
from framework.rl.budgeted_healing import (  # noqa: E402
    POLICIES,
    repair_batch,
    target_only_valid,
    valid_repair,
)

CATEGORIES = ("locator", "timeout", "assertion", "data")
LOCATORS = ("css", "text", "role", "xpath")


def trust_reward(check: Dict, passed: bool) -> float:
    return float(check.get("trust", 1.0 if passed else 0.0))


# ----------------------------------------------------------------- simulation
def make_fault_set(seed: int, n_faults: int, n_families: int, *, family_structured: bool,
                   spurious_rate: float) -> List[Dict]:
    """Synthetic faults.  ``family_structured`` controls whether LLM success
    depends on the page-template family (H3 negative control sets it False)."""
    rng = random.Random(seed)
    families = []
    for f in range(n_families):
        families.append({
            "name": f"tpl{f}",
            "p_llm": rng.betavariate(0.8, 0.8) if family_structured else 0.5,
            "locator": rng.choice(LOCATORS),
            "lines": rng.randint(15, 90),
        })
    tasks = []
    for i in range(n_faults):
        fam = rng.choice(families)
        category = rng.choice(CATEGORIES)
        local_ok = (
            category in ("locator", "timeout") and rng.random() < 0.35
        )
        u = rng.random()
        if u < fam["p_llm"]:
            llm = "ok"
        elif rng.random() < spurious_rate:
            llm = "spurious"
        else:
            llm = "fail"
        outcomes = {}
        if category in ("locator", "timeout"):
            strategy = "rule_locator" if category == "locator" else "rule_timeout"
            outcomes[strategy] = _check("ok" if local_ok else "fail")
        outcomes["llm_rewrite"] = _check(llm)
        tasks.append({
            "id": i,
            "family": fam["name"],
            "diagnosis": {"category": category, "locator_type": fam["locator"]},
            "source": "\n".join("x = 1" for _ in range(fam["lines"])),
            "outcomes": outcomes,
        })
    return tasks


def _check(kind: str) -> Dict:
    if kind == "ok":
        return {"target_passed": True, "contract_preserved": True,
                "regression_passed": True, "spurious": False, "trust": 1.0}
    if kind == "spurious":  # 目标变绿，但断言被删
        return {"target_passed": True, "contract_preserved": False,
                "regression_passed": None, "spurious": True, "trust": 0.0}
    return {"target_passed": False, "contract_preserved": False,
            "regression_passed": None, "spurious": False, "trust": 0.0}


def evaluator(task, arm):
    return task["outcomes"][arm]


def true_valid(task, result) -> bool:
    """Ground-truth validity of the final accepted patch (not what the policy believed)."""
    if not result["attempts"]:
        return False
    last = result["attempts"][-1]
    return valid_repair(last)


def run_policy(tasks, budget, policy, *, validation):
    validator = target_only_valid if validation == "target_only" else valid_repair
    reward_fn = None if validation == "target_only" else trust_reward
    run = repair_batch(tasks, evaluator, budget, policy=policy, validator=validator, reward_fn=reward_fn)
    believed = run["valid_repairs"]
    true_ok = sum(true_valid(t, r) for t, r in zip(tasks, run["results"]))
    return {
        "believed_repairs": believed,
        "true_valid_repairs": true_ok,
        "spurious_accepted": believed - true_ok,
        "llm_calls": run["llm_calls"],
    }


def bootstrap_ci(values: List[float], n_boot=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choice(values) for _ in values) for _ in range(n_boot)
    )
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def paired(rows_a, rows_b, key="true_valid_repairs"):
    diffs = [a[key] - b[key] for a, b in zip(rows_a, rows_b)]
    low, high = bootstrap_ci(diffs)
    return {"mean_diff": round(statistics.mean(diffs), 4), "ci95": [low, high],
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs)}


def simulate(args) -> Dict:
    report: Dict = {"mode": "simulation", "settings": vars(args).copy(), "scenarios": {}}
    report["settings"].pop("func", None)
    scenarios = {
        "family_structured": True,
        "no_family_structure(negative_control)": False,
    }
    for label, structured in scenarios.items():
        scenario = {"budgets": {}}
        for budget in args.budgets:
            per_policy: Dict[str, List[Dict]] = {}
            for seed in range(args.seeds):
                tasks = make_fault_set(
                    10_000 + seed, args.faults, args.families,
                    family_structured=structured, spurious_rate=args.spurious_rate,
                )
                for policy in POLICIES:
                    per_policy.setdefault(policy, []).append(
                        run_policy(tasks, budget, policy, validation="trusted")
                    )
                per_policy.setdefault("fifo+target_only", []).append(
                    run_policy(tasks, budget, "fifo", validation="target_only")
                )
                per_policy.setdefault("budgeted_linucb+target_only", []).append(
                    run_policy(tasks, budget, "budgeted_linucb", validation="target_only")
                )
            summary = {}
            for name, rows in per_policy.items():
                summary[name] = {
                    "true_valid_repairs": round(statistics.mean(r["true_valid_repairs"] for r in rows), 3),
                    "believed_repairs": round(statistics.mean(r["believed_repairs"] for r in rows), 3),
                    "spurious_accepted": round(statistics.mean(r["spurious_accepted"] for r in rows), 3),
                }
            scenario["budgets"][str(budget)] = {
                "summary": summary,
                "paired_vs_fifo": {
                    p: paired(per_policy[p], per_policy["fifo"]) for p in POLICIES if p != "fifo"
                },
                "paired_vs_budgeted_linucb": {
                    p: paired(per_policy[p], per_policy["budgeted_linucb"])
                    for p in ("greedy", "budget_aware", "transfer", "budget_transfer")
                },
                "H1_naive_validation_overcount": paired(
                    per_policy["budgeted_linucb+target_only"], per_policy["budgeted_linucb"],
                    key="believed_repairs",
                ),
                "H1_true_gain_of_trusted_over_target_only": paired(
                    per_policy["budgeted_linucb"], per_policy["budgeted_linucb+target_only"]
                ),
            }
        report["scenarios"][label] = scenario
    return report


# --------------------------------------------------------------------- replay
def replay(args) -> Dict:
    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    rows = [r for r in data["matrix"] if "llm_rewrite" in r["outcomes"]]
    for r in rows:
        r.setdefault("family", r["scenario"])

    def ev(task, arm):
        o = task["outcomes"][arm]
        return {k: o.get(k) for k in ("target_passed", "contract_preserved", "regression_passed")}

    out = {"mode": "replay", "source": str(args.results), "faults": len(rows), "budgets": {}}
    for budget in args.budgets:
        per_policy: Dict[str, List[int]] = {p: [] for p in POLICIES}
        for seed in range(args.seeds):
            order = list(rows)
            random.Random(seed).shuffle(order)
            for policy in POLICIES:
                run = repair_batch(order, ev, budget, policy=policy)
                per_policy[policy].append(run["valid_repairs"])
        out["budgets"][str(budget)] = {
            p: {"mean_valid_repairs": round(statistics.mean(v), 3),
                "ci95_over_orders": list(bootstrap_ci([float(x) for x in v]))}
            for p, v in per_policy.items()
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "healing_scheduler")
    sim = sub.add_parser("simulate", parents=[common])
    sim.add_argument("--seeds", type=int, default=200)
    sim.add_argument("--faults", type=int, default=120)
    sim.add_argument("--families", type=int, default=12)
    sim.add_argument("--spurious-rate", type=float, default=0.35)
    sim.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 40])
    sim.set_defaults(func=simulate)
    rep = sub.add_parser("replay", parents=[common])
    rep.add_argument("--results", type=Path, required=True)
    rep.add_argument("--seeds", type=int, default=20)
    rep.add_argument("--budgets", type=int, nargs="+", default=[6, 12])
    rep.set_defaults(func=replay)
    args = parser.parse_args(argv)
    report = args.func(args)
    if "settings" in report:
        report["settings"]["output_dir"] = str(args.output_dir)
    report["run_id"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{report['mode']}_{report['run_id']}.json"
    payload = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    path.write_text(payload, encoding="utf-8")
    (args.output_dir / f"{report['mode']}_latest.json").write_text(payload, encoding="utf-8")
    print(f"[scheduler-study] report={path}")
    if report["mode"] == "simulation":
        for label, scenario in report["scenarios"].items():
            for budget, block in scenario["budgets"].items():
                print(f"\n== {label}  budget={budget} ==")
                print("policy\ttrue_valid\tbelieved\tspurious_accepted")
                for name, m in block["summary"].items():
                    print(f"{name}\t{m['true_valid_repairs']}\t{m['believed_repairs']}\t{m['spurious_accepted']}")
                for name in ("budget_transfer", "transfer", "budget_aware"):
                    d = block["paired_vs_budgeted_linucb"][name]
                    print(f"  {name} - budgeted_linucb: {d['mean_diff']:+.3f} CI{d['ci95']}")
    else:
        print(json.dumps(report["budgets"], ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
