"""Generate publication-ready figures for Chapters 3, 4, and 5 of the thesis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SUITE = Path(__file__).resolve().parent
FIG_DIR = SUITE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_inno1_comparison():
    d = json.loads((SUITE / "study_inno1/innovation1_results.json").read_text(encoding="utf-8"))
    methods = [
        ("缺陷优先规则", "base", "defects_first_rule"),
        ("审计阈值规则", "base", "audit_threshold_rule"),
        ("Safe-Proj PPO\n(无BC)", "var", "safe_proj_ppo"),
        ("仅模仿学习\n(无PPO)", "var", "bc_only"),
        ("本文 Safe-BC-PPO", "var", "safe_bc_ppo"),
    ]
    splits = [
        ("val900", "验证集 (900 场景)"),
        ("test1800", "留出测试集 (1,800 场景)"),
        ("shift1200_iter4", "分布偏移集 (1,200 场景)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
    colors = ["#8c96a0", "#6c8ebf", "#d79b00", "#82b366", "#c0392b"]

    for ax, (sp_key, sp_title) in zip(axes, splits):
        vals, errs = [], []
        for _, kind, key in methods:
            if kind == "base":
                vals.append(d["baselines"][key][sp_key]["accept_rate_pct"])
                errs.append(0.0)
            else:
                arr = [r[sp_key]["accept_rate_pct"] for r in d["variants"][key]]
                vals.append(float(np.mean(arr)))
                errs.append(float(np.std(arr)))
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, yerr=errs, capsize=3, color=colors, width=0.62, edgecolor="#333", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in methods], fontsize=8.5, rotation=15)
        ax.set_title(sp_title, fontsize=11, fontweight="bold")
        ax.set_ylabel("安全达标率 (%)", fontsize=9.5)
        ymin = max(0, min(vals) - (6 if sp_key != "shift1200_iter4" else 8))
        ymax = min(100, max(vals) + 4)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("创新一（第三章）：Safe-BC-PPO 与基线/消融方法对比及分布偏移泛化", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_inno1_comparison_generalization.png", bbox_inches="tight")
    plt.close(fig)


def fig2_inno2_budget_scaling():
    d = json.loads((SUITE / "study_inno2/innovation2_results.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=180)

    # Left: Spree real historical fault replay (B=6, 12, 20)
    ax = axes[0]
    budgets = ["6", "12", "20"]
    b_x = np.arange(len(budgets))
    series_spree = [
        ("FIFO", "fifo", "#8c96a0", "--", "o"),
        ("原 LinUCB", "budgeted_linucb", "#d79b00", "-.", "s"),
        ("预算迁移版", "budget_transfer", "#6c8ebf", ":", "^"),
        ("贪心策略 (α=0)", "greedy", "#27ae60", "--", "D"),
        ("本文 IntentVOI", "intent_voi_full", "#c0392b", "-", "*"),
    ]
    for label, key, color, ls, mk in series_spree:
        ys = [d["replay"]["Spree"][b]["seeds_10"][key] for b in budgets]
        ax.plot(b_x, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=7)
    ax.set_xticks(b_x)
    ax.set_xticklabels([f"B={b}" for b in budgets], fontsize=10)
    ax.set_ylabel("平均有效修复数", fontsize=10)
    ax.set_title("(a) Spree 真实历史故障回放 (24 故障)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower right")

    # Right: 80-batch structured stress benchmark (B=12, 24, 36)
    ax = axes[1]
    s_budgets = ["12", "24", "36"]
    sx = np.arange(len(s_budgets))
    for label, key, color, ls, mk in series_spree:
        ys = [d["stress"]["family_structured"][b]["means"][key] for b in s_budgets]
        ax.plot(sx, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=7)
        if key in ("intent_voi_full", "budget_transfer", "greedy"):
            for xi, yi in zip(sx, ys):
                offset = 0.45 if key == "intent_voi_full" else (-1.05 if key == "greedy" else -0.45)
                ax.text(xi, yi + offset, f"{yi:.2f}", ha="center", fontsize=8, color=color)
    ax.set_xticks(sx)
    ax.set_xticklabels([f"B={b}" for b in s_budgets], fontsize=10)
    ax.set_ylabel("平均有效修复数 (80 批均值)", fontsize=10)
    ax.set_title("(b) 模板相关故障集预算扩展 (120 故障/批)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("创新二（第四章）：IntentVOIBandit 在真实回放与跨预算场景下的有效修复数对比", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_inno2_budget_scaling.png", bbox_inches="tight")
    plt.close(fig)


def fig3_inno2_intent_guard_and_spurious():
    d2 = json.loads((SUITE / "study_inno2/innovation2_results.json").read_text(encoding="utf-8"))
    db = json.loads((SUITE / "study_inno2/browser_guard_results.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=180)

    # Left: Browser multi-granularity intent guard
    ax = axes[0]
    guards = [
        ("仅看正常页面", "green_only"),
        ("粗粒度探针\n(原 A 版)", "coarse_guard"),
        ("多粒度意图门禁\n(本文改进版)", "multi_granularity_guard"),
    ]
    gx = np.arange(len(guards))
    prec = [db["summary"][k]["precision_pct"] for _, k in guards]
    mscore = [db["summary"][k]["mutation_score_pct"] for _, k in guards]
    w = 0.34
    b1 = ax.bar(gx - w / 2, prec, width=w, label="通过候选中完全有效占比 (%)", color="#6c8ebf", edgecolor="#333")
    b2 = ax.bar(gx + w / 2, mscore, width=w, label="留出变异检出率 (%)", color="#c0392b", edgecolor="#333")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in guards], fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("百分比 (%)", fontsize=10)
    ax.set_title("(a) 真实 Chromium 浏览器反事实意图门禁对比", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")

    # Right: Spurious repair sensitivity
    ax = axes[1]
    rates = ["0.0", "0.35", "0.65"]
    rx = np.arange(len(rates))
    sp = d2["spurious_study"]
    trusted_valid = [sp[r]["trusted_true_valid"] for r in rates]
    naive_valid = [sp[r]["naive_true_valid"] for r in rates]
    naive_spurious = [sp[r]["naive_spurious"] for r in rates]
    ax.bar(rx - w / 2, trusted_valid, width=w, label="意图门禁：真实有效修复", color="#27ae60", edgecolor="#333")
    ax.bar(rx + w / 2, naive_valid, width=w, label="仅变绿验收：真实有效修复", color="#6c8ebf", edgecolor="#333")
    ax.bar(rx + w / 2, naive_spurious, bottom=naive_valid, width=w, label="仅变绿验收：误接受伪修复", color="#e67e22", hatch="//", edgecolor="#333")
    ax.set_xticks(rx)
    ax.set_xticklabels(["伪修复率 0%", "伪修复率 35%", "伪修复率 65%"], fontsize=9.5)
    ax.set_ylabel("平均修复数 (B=24, 60 批)", fontsize=10)
    ax.set_title("(b) 不同伪修复率下的真实有效修复与伪修复漏检", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("测试意图保护机制（第四章/第五章）：浏览器反事实门禁与伪修复鲁棒性", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_inno2_intent_guard_spurious.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_inno1_comparison()
    fig2_inno2_budget_scaling()
    fig3_inno2_intent_guard_and_spurious()
    print("Generated 3 thesis figures in", FIG_DIR)
