"""Generate publication-ready thesis figures for Chapter 3 (Upgraded CG-COS)."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
submod = json.loads((HERE / "submodular_adaptive_summary.json").read_text(encoding="utf-8"))

# Figure 1: Budget Sensitivity Comparison (B=3, 4, 5)
fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=220)
budgets = ["3", "4", "5"]
x = np.arange(len(budgets))
methods = [
    ("single", "单次直接生成 (Single)", "#94a3b8", "base"),
    ("lexical_rag", "字词检索 (Lexical RAG)", "#64748b", "base"),
    ("rerank_c", "仅语义契约重排 (Rerank-C)", "#3b82f6", "base"),
    ("generic_rev", "通用二次反思 (Generic-Rev)", "#f59e0b", "base"),
    ("cf_a_submod_tau0", "通用反事实次模 (CF-A)", "#10b981", "submod"),
    ("cg_cos_submod_tau0", "本文 CG-COS (完整版)", "#dc2626", "submod"),
]
width = 0.13
for idx, (key, label, color, src) in enumerate(methods):
    vals = [
        summary["by_budget"][b]["arms"][key]["detection_rate_pct"]
        if src == "base"
        else submod["ablations"][key]["by_budget"][b]["detection_rate_pct"]
        for b in budgets
    ]
    offset = (idx - (len(methods) - 1) / 2) * width
    bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="white", linewidth=0.6)
    for bar, v in zip(bars, vals):
        if key in ("single", "generic_rev", "cg_cos_submod_tau0"):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold" if key == "cg_cos_submod_tau0" else "normal")

ax.set_xticks(x)
ax.set_xticklabels(["紧预算 B = 3", "中等预算 B = 4", "主预算 B = 5"], fontsize=11)
ax.set_ylabel("留出故障检出率 (%)", fontsize=11)
ax.set_ylim(55, 107)
ax.set_title("第三章：不同断言预算下各方法留出故障检出率对比（8类真实Spree业务 / 162故障）", fontsize=11.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=2, loc="upper left", fontsize=8.5, frameon=True)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_inno1_budget_comparison.png", dpi=220)
plt.close(fig)

# Figure 2: Pareto Frontier (Detection Rate vs Token Cost at B=5)
fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=220)
cg_pts = submod["pareto_cg_cos"]
cf_pts = submod["pareto_cf_a"]

cg_tok = [p["logical_tokens"] / 1000.0 for p in cg_pts]
cg_det = [p["by_budget"]["5"]["detection_rate_pct"] for p in cg_pts]
cf_tok = [p["logical_tokens"] / 1000.0 for p in cf_pts]
cf_det = [p["by_budget"]["5"]["detection_rate_pct"] for p in cf_pts]

ax.plot(cg_tok, cg_det, "-o", color="#dc2626", linewidth=2.2, markersize=5.5, label="自适应 CG-COS (β=2.0, 随 τ 变化)")
ax.plot(cf_tok, cf_det, "-s", color="#10b981", linewidth=2.0, markersize=5.0, label="自适应 CF-A (β=0.0, 随 τ 变化)")

# Annotate key tau points
for p in cg_pts:
    if p["tau"] in (0.0, 0.25, 0.35):
        ax.annotate(f"τ={p['tau']:.2f}\n({p['by_budget']['5']['detection_rate_pct']:.1f}%)",
                    xy=(p["logical_tokens"] / 1000.0, p["by_budget"]["5"]["detection_rate_pct"]),
                    xytext=(-18, -26 if p["tau"] == 0.0 else 10), textcoords="offset points",
                    fontsize=8, color="#991b1b", fontweight="bold")

# Plot fixed baselines
base_styles = [
    ("single", "Single (75.9%)", "#64748b", "^"),
    ("lexical_rag", "Lexical RAG (79.0%)", "#475569", "v"),
    ("rerank_c", "Rerank-C (77.8%)", "#2563eb", "D"),
    ("generic_rev", "Generic-Rev (85.8%)", "#d97706", "P"),
]
for key, label, color, marker in base_styles:
    a = summary["by_budget"]["5"]["arms"][key]
    ax.scatter(a["logical_tokens"] / 1000.0, a["detection_rate_pct"], s=85, color=color, marker=marker, zorder=5, label=label)

ax.set_xlabel("逻辑总令牌消耗 (千 Tokens，40条留出轨迹)", fontsize=11)
ax.set_ylabel("留出故障检出率 (%, B = 5)", fontsize=11)
ax.set_ylim(72, 103)
ax.set_xlim(12, 85)
ax.set_title("残留风险自适应早停的精度–成本帕累托前沿（B = 5）", fontsize=11.5, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_inno1_pareto_adaptive.png", dpi=220)
plt.close(fig)

# Figure 3: Ablation & Per-Family Breakdown (B=5)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.35]})

ab_items = [
    ("完整 CG-COS", submod["ablations"]["cg_cos_submod_tau0"]["by_budget"]["5"]["detection_rate_pct"], "#dc2626"),
    ("早停 τ=0.25", [p for p in cg_pts if p["tau"] == 0.25][0]["by_budget"]["5"]["detection_rate_pct"], "#ef4444"),
    ("去契约权重\n(β=0)", submod["ablations"]["cg_cos_no_contract_w"]["by_budget"]["5"]["detection_rate_pct"], "#f97316"),
    ("去契约检索\n(仅CF-A)", submod["ablations"]["cf_a_submod_tau0"]["by_budget"]["5"]["detection_rate_pct"], "#10b981"),
    ("去反事实反馈\n(通用反思)", summary["by_budget"]["5"]["arms"]["generic_rev"]["detection_rate_pct"], "#f59e0b"),
    ("单次直接生成\n(Single)", summary["by_budget"]["5"]["arms"]["single"]["detection_rate_pct"], "#94a3b8"),
]
y_pos = np.arange(len(ab_items))
ax1.barh(y_pos, [v for _, v, _ in ab_items], color=[c for _, _, c in ab_items], height=0.6)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([n for n, _, _ in ab_items], fontsize=9)
ax1.invert_yaxis()
ax1.set_xlim(65, 106)
ax1.set_xlabel("留出故障检出率 (%, B = 5)", fontsize=10)
ax1.set_title("(a) 核心模块消融对比", fontsize=11, fontweight="bold")
ax1.grid(axis="x", linestyle="--", alpha=0.35)
for i, (_, v, _) in enumerate(ab_items):
    ax1.text(v + 0.6, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold" if i == 0 else "normal")

fams = [
    ("increase", "加量"), ("remove", "删商品"), ("hit", "搜索命中"), ("miss", "搜索空"),
    ("price_floor", "最低价"), ("clear_filter", "清筛选"), ("checkout_summary", "结算摘要"), ("invalid_coupon", "无效优惠"),
]
fx = np.arange(len(fams))
s_rates = [summary["by_budget"]["5"]["arms"]["single"]["by_family"][f]["killed"] /
           summary["by_budget"]["5"]["arms"]["single"]["by_family"][f]["total"] * 100 for f, _ in fams]
g_rates = [summary["by_budget"]["5"]["arms"]["generic_rev"]["by_family"][f]["killed"] /
           summary["by_budget"]["5"]["arms"]["generic_rev"]["by_family"][f]["total"] * 100 for f, _ in fams]
o_rates = [submod["ablations"]["cg_cos_submod_tau0"]["by_budget"]["5"]["by_family"][f]["killed"] /
           submod["ablations"]["cg_cos_submod_tau0"]["by_budget"]["5"]["by_family"][f]["total"] * 100 for f, _ in fams]
w2 = 0.25
ax2.bar(fx - w2, s_rates, w2, label="Single", color="#94a3b8")
ax2.bar(fx, g_rates, w2, label="Generic-Rev", color="#f59e0b")
ax2.bar(fx + w2, o_rates, w2, label="CG-COS (完整版)", color="#dc2626")
ax2.set_xticks(fx)
ax2.set_xticklabels([cn for _, cn in fams], fontsize=9)
ax2.set_ylim(50, 108)
ax2.set_ylabel("留出故障检出率 (%)", fontsize=10)
ax2.set_title("(b) 8类真实 Spree 业务逐类检出率 (B = 5)", fontsize=11, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="lower left", fontsize=8.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_inno1_ablation_family.png", dpi=220)
plt.close(fig)
print("Generated 3 figures in", FIG_DIR)
