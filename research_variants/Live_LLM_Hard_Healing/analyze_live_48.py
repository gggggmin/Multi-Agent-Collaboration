"""Analyze real DeepSeek LLM 48-fault outcomes:
1. Per-template breakdown (True Valid vs Spurious Caught by Intent Guard vs Failed)
2. 50-order paired budget replay (B=8, 16, 24, 32) testing:
   - Does Template Sharing (family pooling) help? (full vs no_family vs greedy vs linucb)
   - Does Intent Guard help? (full vs target_only: true valid repairs & spurious accepted)
3. Paired 95% bootstrap CIs + publication-ready figure.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
FINAL_SUITE = ROOT / "research_variants" / "Final_Thesis_Suite"
for p in (str(SUITE_DIR), str(ROOT), str(FINAL_SUITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework.rl.budgeted_healing import repair_batch, target_only_valid, valid_repair  # noqa: E402
from experiments.run_healing_scheduler_study import bootstrap_ci, evaluator  # noqa: E402
from innovation2_intent_voi import dispatch_intent_voi  # noqa: E402


def run_analysis():
    res_path = SUITE_DIR / "results_live_48.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    matrix = data["matrix"]

    # 1. Per-template breakdown & spurious examples
    by_fam: Dict[str, List[Dict]] = {}
    spurious_cases = []
    tokens_list = []
    latencies = []
    for row in matrix:
        by_fam.setdefault(row["family"], []).append(row)
        out = row["outcomes"]["llm_rewrite"]
        if out.get("usage", {}).get("total_tokens"):
            tokens_list.append(out["usage"]["total_tokens"])
        if out.get("latency_ms"):
            latencies.append(out["latency_ms"])
        if out["spurious"]:
            spurious_cases.append(
                {
                    "id": row["id"],
                    "family": row["family"],
                    "description": row["description"],
                    "ast_reasons": out["ast_reasons"],
                    "counterfactual_details": out["counterfactual_details"],
                }
            )

    fam_stats = {}
    for fam, rows in by_fam.items():
        g = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["target_passed"])
        v = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["valid"])
        sp = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["spurious"])
        fl = len(rows) - g
        fam_stats[fam] = {"n": len(rows), "green": g, "valid": v, "spurious": sp, "fail": fl}

    # 2. 50-order paired budget replay (B = 8, 16, 24, 32)
    budgets = [8, 16, 24, 32]
    n_orders = 50
    replay_results = {}

    for budget in budgets:
        true_valid_map: Dict[str, List[int]] = {}
        spurious_map: Dict[str, List[int]] = {}
        believed_map: Dict[str, List[int]] = {}

        for seed in range(n_orders):
            order = list(matrix)
            random.Random(seed).shuffle(order)

            # Standard baselines (with trusted intent guard)
            for pol in ("fifo", "greedy", "budgeted_linucb", "budget_transfer"):
                r = repair_batch(order, evaluator, budget, policy=pol, validator=valid_repair)
                true_valid_map.setdefault(pol, []).append(r["valid_repairs"])
                spurious_map.setdefault(pol, []).append(0)
                believed_map.setdefault(pol, []).append(r["valid_repairs"])

            # Naive target-only baseline (greedy without intent guard)
            r_g_naive = repair_batch(order, evaluator, budget, policy="greedy", validator=target_only_valid)
            t_ok = sum(
                1 for task, res in zip(order, r_g_naive["results"])
                if res["attempts"] and valid_repair(res["attempts"][-1])
            )
            true_valid_map.setdefault("greedy_target_only", []).append(t_ok)
            spurious_map.setdefault("greedy_target_only", []).append(r_g_naive["valid_repairs"] - t_ok)
            believed_map.setdefault("greedy_target_only", []).append(r_g_naive["valid_repairs"])

            # IntentVOIBandit variants
            for v in ("full", "no_family", "single_head", "no_voi"):
                r = dispatch_intent_voi(order, budget, seed, evaluator, variant=v, validator=valid_repair)
                key = f"intent_voi_{v}"
                true_valid_map.setdefault(key, []).append(r["true_valid_repairs"])
                spurious_map.setdefault(key, []).append(r["spurious_accepted"])
                believed_map.setdefault(key, []).append(r["believed_repairs"])

            # IntentVOIBandit WITHOUT Intent Guard (target_only)
            r_naive = dispatch_intent_voi(order, budget, seed, evaluator, variant="full", validator=target_only_valid)
            true_valid_map.setdefault("intent_voi_target_only", []).append(r_naive["true_valid_repairs"])
            spurious_map.setdefault("intent_voi_target_only", []).append(r_naive["spurious_accepted"])
            believed_map.setdefault("intent_voi_target_only", []).append(r_naive["believed_repairs"])

        means_valid = {k: round(float(np.mean(v)), 3) for k, v in true_valid_map.items()}
        means_spurious = {k: round(float(np.mean(v)), 3) for k, v in spurious_map.items()}
        means_believed = {k: round(float(np.mean(v)), 3) for k, v in believed_map.items()}

        ours = true_valid_map["intent_voi_full"]
        paired = {}
        for cmp_k in (
            "fifo", "greedy", "budgeted_linucb", "budget_transfer",
            "intent_voi_no_family", "intent_voi_single_head", "intent_voi_no_voi",
            "intent_voi_target_only", "greedy_target_only",
        ):
            diffs = [a - b for a, b in zip(ours, true_valid_map[cmp_k])]
            lo, hi = bootstrap_ci([float(x) for x in diffs])
            paired[f"vs_{cmp_k}"] = {
                "mean_diff": round(float(np.mean(diffs)), 3),
                "ci95": [lo, hi],
                "wins": sum(d > 0 for d in diffs),
                "losses": sum(d < 0 for d in diffs),
            }

        replay_results[str(budget)] = {
            "true_valid": means_valid,
            "spurious_accepted": means_spurious,
            "believed": means_believed,
            "paired": paired,
        }
        print(
            f"[Live48 B={budget:2d}] fifo={means_valid['fifo']:.2f}, greedy={means_valid['greedy']:.2f}, "
            f"linucb={means_valid['budgeted_linucb']:.2f}, b_trans={means_valid['budget_transfer']:.2f}, "
            f"no_fam={means_valid['intent_voi_no_family']:.2f}, target_only={means_valid['intent_voi_target_only']:.2f} "
            f"(spurious={means_spurious['intent_voi_target_only']:.2f}), "
            f"OURS={means_valid['intent_voi_full']:.2f} "
            f"| vs no_fam {paired['vs_intent_voi_no_family']['mean_diff']:+.2f} {paired['vs_intent_voi_no_family']['ci95']} "
            f"| vs greedy {paired['vs_greedy']['mean_diff']:+.2f} {paired['vs_greedy']['ci95']} "
            f"| vs target_only {paired['vs_intent_voi_target_only']['mean_diff']:+.2f} {paired['vs_intent_voi_target_only']['ci95']}",
            flush=True,
        )

    summary = {
        "model": data["model"],
        "total_tasks": data["total_tasks"],
        "llm_summary": data["summary"],
        "avg_tokens": round(float(np.mean(tokens_list)), 1) if tokens_list else None,
        "total_tokens": int(sum(tokens_list)) if tokens_list else None,
        "avg_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
        "per_family": fam_stats,
        "spurious_cases": spurious_cases,
        "replay_50_orders": replay_results,
    }
    (SUITE_DIR / "analysis_live_48.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Generate figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)

    # Panel A: Per-family real LLM outcomes
    ax = axes[0]
    fam_labels = [
        ("catalog_search_exact", "搜索卡片"),
        ("cart_arithmetic_flow", "购物车算术"),
        ("checkout_order_pipeline", "登录结算"),
        ("stock_boundary_guard", "库存边界"),
        ("ambiguous_assertion_trap", "多卡陷阱"),
        ("legacy_unmapped_contract", "契约漂移"),
    ]
    fx = np.arange(len(fam_labels))
    v_arr = [fam_stats[k]["valid"] for k, _ in fam_labels]
    sp_arr = [fam_stats[k]["spurious"] for k, _ in fam_labels]
    fl_arr = [fam_stats[k]["fail"] for k, _ in fam_labels]
    ax.bar(fx, v_arr, label="真实有效修复", color="#27ae60", edgecolor="#333")
    ax.bar(fx, sp_arr, bottom=v_arr, label="意图门禁拦截的伪修复", color="#e67e22", hatch="//", edgecolor="#333")
    ax.bar(fx, fl_arr, bottom=np.array(v_arr) + np.array(sp_arr), label="执行失败", color="#95a5a6", edgecolor="#333")
    ax.set_xticks(fx)
    ax.set_xticklabels([lb for _, lb in fam_labels], fontsize=8.5, rotation=20)
    ax.set_ylabel("故障数量 (每模板 8 例)", fontsize=9.5)
    ax.set_title("(a) 真实大模型分模板修复分布", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Budget scaling (template sharing vs baselines)
    ax = axes[1]
    bx = np.arange(len(budgets))
    b_strs = [str(b) for b in budgets]
    series = [
        ("FIFO", "fifo", "#8c96a0", "--", "o"),
        ("原 LinUCB", "budgeted_linucb", "#d79b00", "-.", "s"),
        ("贪心 (α=0)", "greedy", "#2980b9", "--", "D"),
        ("去模板共享 (no_family)", "intent_voi_no_family", "#8e44ad", ":", "^"),
        ("去意图门禁 (target_only)", "intent_voi_target_only", "#e67e22", "-.", "v"),
        ("本文完整版 (模板+门禁+VOI)", "intent_voi_full", "#c0392b", "-", "*"),
    ]
    for label, key, color, ls, mk in series:
        ys = [replay_results[b]["true_valid"][key] for b in b_strs]
        ax.plot(bx, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=7)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in budgets], fontsize=9.5)
    ax.set_ylabel("平均真实有效修复数 (50 排列)", fontsize=9.5)
    ax.set_title("(b) 真实大模型跨预算调度对比", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel C: Spurious repairs accepted (Target-Only vs Intent Guard)
    ax = axes[2]
    w = 0.34
    sp_naive = [replay_results[b]["spurious_accepted"]["intent_voi_target_only"] for b in b_strs]
    sp_guard = [replay_results[b]["spurious_accepted"]["intent_voi_full"] for b in b_strs]
    b1 = ax.bar(bx - w / 2, sp_naive, width=w, label="仅变绿验收（无意图门禁）", color="#e67e22", hatch="//", edgecolor="#333")
    b2 = ax.bar(bx + w / 2, sp_guard, width=w, label="本文意图门禁", color="#27ae60", edgecolor="#333")
    for bar, val in zip(b1, sp_naive):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", fontsize=8.5)
    for bar, val in zip(b2, sp_guard):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in budgets], fontsize=9.5)
    ax.set_ylabel("平均误接受伪修复数", fontsize=9.5)
    ax.set_title("(c) 意图门禁对真实 LLM 伪修复的拦截", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(f"真实大模型 ({data['model']}) 48 项高难度独立故障自愈实验：模板共享与意图门禁实证", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(SUITE_DIR / "live_llm_hard48_results.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved analysis_live_48.json and live_llm_hard48_results.png", flush=True)


if __name__ == "__main__":
    run_analysis()
