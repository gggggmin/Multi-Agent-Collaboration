"""Optuna TPE Hyperparameter & Reward-Weight Optimization for Safe-BC-PPO.

Strictly isolated in `research_variants/Optuna_Safe_BC_PPO/` (all previous
variants and Final_Thesis_Suite remain untouched).

Scientific protocol:
  1. No circular evaluation: Optuna optimizes an external, weight-independent
     utility combining standard acceptance rate, shifted acceptance rate, and
     average cost.
  2. No test-set leakage: Optuna only sees dedicated tuning validation sets
     (seed=20261127 std + seed=20261128 shift). Final evaluation is performed
     on the completely held-out benchmarks (val900=20261212, test1800=20261213,
     test1800_iter5, shift1200=20261215) across 6 full seeds (410-415).
  3. Trial 0 is explicitly enqueued with the default configuration so Optuna
     directly benchmarks against the default baseline.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
from stable_baselines3 import PPO

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
FINAL_SUITE = ROOT / "research_variants" / "Final_Thesis_Suite"
for p in (str(ROOT), str(FINAL_SUITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework.rl.safe_generation_env import RewardWeights, SafeGenerationEnv  # noqa: E402
from experiments.run_generation_policy_benchmark import build_scenarios  # noqa: E402
from innovation1_bc_ppo import (  # noqa: E402
    SafeProjectedEnv,
    bc_warmstart,
    build_shifted_scenarios,
    evaluate_scenarios,
    linear_schedule,
    paired_bootstrap_ci,
)


def train_with_params(seed: int, params: Dict, timesteps: int) -> PPO:
    weights = RewardWeights(
        success_reward=params["success_reward"],
        cost_weight=params["cost_weight"],
        step_error_fix=params["step_error_fix"],
        step_hallucination_fix=params["step_hallucination_fix"],
        step_evidence_gain=params["step_evidence_gain"],
        step_coverage_gain=params["step_coverage_gain"],
        max_iter_penalty=params["max_iter_penalty"],
    )
    base_env = SafeGenerationEnv({"max_iterations": 4, "reward_weights": weights})
    train_env = SafeProjectedEnv(base_env, violation_penalty=params["violation_penalty"])
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=linear_schedule(params["initial_lr"], 3e-5),
        gamma=0.97,
        n_steps=256,
        batch_size=64,
        n_epochs=8,
        ent_coef=params["ent_coef"],
        clip_range=0.2,
        seed=seed,
        device="cpu",
        policy_kwargs={"net_arch": [64, 64]},
    )
    bc_warmstart(
        model,
        seed,
        episodes=600,
        epochs=12,
        smooth_eps=params["smooth_eps"],
        max_iterations=4,
        teacher="audit_threshold_rule",
    )
    model.set_random_seed(seed)
    model.learn(total_timesteps=timesteps)
    return model


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    models_dir = OUT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Dedicated tuning validation sets (strictly disjoint from all test splits)
    tune_std = build_scenarios(20261127, 900)
    tune_shift = build_shifted_scenarios(20261128, 600)

    default_params = {
        "success_reward": 20.0,
        "cost_weight": 1.5,
        "step_error_fix": 2.5,
        "step_hallucination_fix": 2.0,
        "step_evidence_gain": 3.0,
        "step_coverage_gain": 8.0,
        "max_iter_penalty": 12.0,
        "violation_penalty": 0.25,
        "smooth_eps": 0.08,
        "ent_coef": 0.015,
        "initial_lr": 3e-4,
    }

    trial_history = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "success_reward": trial.suggest_float("success_reward", 12.0, 35.0),
            "cost_weight": trial.suggest_float("cost_weight", 0.5, 3.0),
            "step_error_fix": trial.suggest_float("step_error_fix", 1.0, 5.0),
            "step_hallucination_fix": trial.suggest_float("step_hallucination_fix", 1.0, 5.0),
            "step_evidence_gain": trial.suggest_float("step_evidence_gain", 1.0, 6.0),
            "step_coverage_gain": trial.suggest_float("step_coverage_gain", 4.0, 12.0),
            "max_iter_penalty": trial.suggest_float("max_iter_penalty", 8.0, 24.0),
            "violation_penalty": trial.suggest_float("violation_penalty", 0.05, 0.8),
            "smooth_eps": trial.suggest_float("smooth_eps", 0.03, 0.22),
            "ent_coef": trial.suggest_float("ent_coef", 0.005, 0.04, log=True),
            "initial_lr": trial.suggest_float("initial_lr", 1e-4, 6e-4, log=True),
        }
        # Train 1 fast seed (500 + trial.number % 3) for 16,384 steps during search
        model = train_with_params(seed=501, params=params, timesteps=16384)
        r_std = evaluate_scenarios(tune_std, "revision_ppo", model, max_iterations=4)
        r_sh = evaluate_scenarios(tune_shift, "revision_ppo", model, max_iterations=4)
        # External, weight-independent utility (higher is better)
        utility = (
            0.60 * r_std["accept_rate_pct"]
            + 0.40 * r_sh["accept_rate_pct"]
            - 1.5 * r_std["avg_cost"]
        )
        trial_history.append(
            {
                "trial": trial.number,
                "utility": round(utility, 4),
                "tune_std_acc": r_std["accept_rate_pct"],
                "tune_shift_acc": r_sh["accept_rate_pct"],
                "tune_std_cost": r_std["avg_cost"],
                "params": {k: round(v, 6) for k, v in params.items()},
            }
        )
        print(
            f"[Optuna Trial {trial.number:2d}] utility={utility:6.3f} "
            f"| tune_std={r_std['accept_rate_pct']:5.2f}% | tune_shift={r_sh['accept_rate_pct']:5.2f}% "
            f"| cost={r_std['avg_cost']:.4f}",
            flush=True,
        )
        return utility

    print("=== Phase 1: Optuna TPE Search (20 trials on independent validation sets) ===", flush=True)
    t0 = time.time()
    sampler = optuna.samplers.TPESampler(seed=20261213)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(default_params)
    study.optimize(objective, n_trials=20)
    search_s = round(time.time() - t0, 1)

    best_params = dict(study.best_params)
    print(f"\nBest trial #{study.best_trial.number}: utility={study.best_value:.3f} (elapsed {search_s}s)", flush=True)
    print("Best params:", json.dumps({k: round(v, 5) for k, v in best_params.items()}, indent=2), flush=True)

    # =========================================================================
    # Phase 2: Full 6-seed training (410-415, 32,768 steps) & held-out evaluation
    # =========================================================================
    print("\n=== Phase 2: Full 6-Seed Held-Out Evaluation (410-415, 32,768 steps) ===", flush=True)
    val900 = build_scenarios(20261212, 900)
    test1800 = build_scenarios(20261213, 1800)
    shift1200 = build_shifted_scenarios(20261215, 1200)

    splits = {
        "val900": (val900, 4),
        "test1800": (test1800, 4),
        "test1800_iter5": (test1800, 5),
        "shift1200_iter4": (shift1200, 4),
    }

    # Evaluate baselines + saved default_safe_bc_ppo (exact paired vectors)
    baselines = {}
    for bname in ("defects_first_rule", "audit_threshold_rule"):
        baselines[bname] = {
            sp: evaluate_scenarios(sc, bname, max_iterations=mi)
            for sp, (sc, mi) in splits.items()
        }

    seeds = list(range(410, 416))
    default_rows = []
    optuna_rows = []

    for seed in seeds:
        # Load untouched default Safe-BC-PPO from Final_Thesis_Suite
        def_model = PPO.load(
            FINAL_SUITE / "study_inno1" / "models" / f"safe_bc_ppo_{seed}.zip",
            device="cpu",
        )
        default_rows.append(
            {
                "seed": seed,
                **{
                    sp: evaluate_scenarios(sc, "revision_ppo", def_model, max_iterations=mi)
                    for sp, (sc, mi) in splits.items()
                },
            }
        )

        # Train new Optuna-tuned Safe-BC-PPO
        opt_model = train_with_params(seed=seed, params=best_params, timesteps=32768)
        opt_model.save(models_dir / f"optuna_safe_bc_ppo_{seed}.zip")
        optuna_rows.append(
            {
                "seed": seed,
                **{
                    sp: evaluate_scenarios(sc, "revision_ppo", opt_model, max_iterations=mi)
                    for sp, (sc, mi) in splits.items()
                },
            }
        )
        print(
            f"  Seed {seed} | test1800: default={default_rows[-1]['test1800']['accept_rate_pct']:.2f}% "
            f"vs optuna={optuna_rows[-1]['test1800']['accept_rate_pct']:.2f}% "
            f"| shift1200: default={default_rows[-1]['shift1200_iter4']['accept_rate_pct']:.2f}% "
            f"vs optuna={optuna_rows[-1]['shift1200_iter4']['accept_rate_pct']:.2f}%",
            flush=True,
        )

    # Paired bootstrap CIs
    summary_table = {}
    paired_cis = {}
    for sp in splits:
        opt_vec = np.mean([r[sp]["accepted_vec"] for r in optuna_rows], axis=0)
        def_vec = np.mean([r[sp]["accepted_vec"] for r in default_rows], axis=0)
        aud_vec = np.asarray(baselines["audit_threshold_rule"][sp]["accepted_vec"], float)
        dfc_vec = np.asarray(baselines["defects_first_rule"][sp]["accepted_vec"], float)

        summary_table[sp] = {
            "defects_first_rule": {
                "acc": baselines["defects_first_rule"][sp]["accept_rate_pct"],
                "cost": baselines["defects_first_rule"][sp]["avg_cost"],
            },
            "audit_threshold_rule": {
                "acc": baselines["audit_threshold_rule"][sp]["accept_rate_pct"],
                "cost": baselines["audit_threshold_rule"][sp]["avg_cost"],
            },
            "default_safe_bc_ppo": {
                "acc": round(float(np.mean([r[sp]["accept_rate_pct"] for r in default_rows])), 3),
                "cost": round(float(np.mean([r[sp]["avg_cost"] for r in default_rows])), 4),
                "counts": [r[sp]["accepted"] for r in default_rows],
            },
            "optuna_safe_bc_ppo": {
                "acc": round(float(np.mean([r[sp]["accept_rate_pct"] for r in optuna_rows])), 3),
                "cost": round(float(np.mean([r[sp]["avg_cost"] for r in optuna_rows])), 4),
                "counts": [r[sp]["accepted"] for r in optuna_rows],
            },
        }
        d_def, lo_def, hi_def = paired_bootstrap_ci(opt_vec, def_vec)
        d_aud, lo_aud, hi_aud = paired_bootstrap_ci(opt_vec, aud_vec)
        d_dfc, lo_dfc, hi_dfc = paired_bootstrap_ci(opt_vec, dfc_vec)
        paired_cis[sp] = {
            "optuna_vs_default": {"diff_pct": d_def, "ci95": [lo_def, hi_def]},
            "optuna_vs_audit_threshold": {"diff_pct": d_aud, "ci95": [lo_aud, hi_aud]},
            "optuna_vs_defects_first": {"diff_pct": d_dfc, "ci95": [lo_dfc, hi_dfc]},
        }
        print(
            f"[Summary {sp:15s}] default={summary_table[sp]['default_safe_bc_ppo']['acc']:.2f}% "
            f"| optuna={summary_table[sp]['optuna_safe_bc_ppo']['acc']:.2f}% "
            f"| optuna-default={d_def:+.3f}% CI={paired_cis[sp]['optuna_vs_default']['ci95']}",
            flush=True,
        )

    payload = {
        "search_seconds": search_s,
        "best_trial_number": study.best_trial.number,
        "best_utility": round(float(study.best_value), 4),
        "default_params": default_params,
        "best_params": {k: round(float(v), 6) for k, v in best_params.items()},
        "trial_history": trial_history,
        "summary": summary_table,
        "paired_cis": paired_cis,
    }
    (OUT_DIR / "optuna_bc_ppo_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Plot optimization trace + held-out comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    ax = axes[0]
    ts = [t["trial"] for t in trial_history]
    us = [t["utility"] for t in trial_history]
    best_so_far = np.maximum.accumulate(us)
    ax.plot(ts, us, "o--", color="#6c8ebf", alpha=0.75, label="单次 Trial 效用")
    ax.plot(ts, best_so_far, "-", color="#c0392b", linewidth=2.2, label="历史最优效用")
    ax.axhline(us[0], color="#27ae60", linestyle=":", linewidth=1.6, label=f"默认参数基线 ({us[0]:.2f})")
    ax.set_xlabel("Optuna TPE 试验轮次 (Trial)")
    ax.set_ylabel("独立验证集外部效用 (Utility)")
    ax.set_title("(a) Optuna TPE 搜索过程（独立验证集）", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    sp_labels = ["val900\n(4轮)", "test1800\n(4轮)", "test1800\n(5轮泛化)", "shift1200\n(分布偏移)"]
    sp_keys = ["val900", "test1800", "test1800_iter5", "shift1200_iter4"]
    x = np.arange(len(sp_keys))
    w = 0.25
    aud_y = [summary_table[k]["audit_threshold_rule"]["acc"] for k in sp_keys]
    def_y = [summary_table[k]["default_safe_bc_ppo"]["acc"] for k in sp_keys]
    opt_y = [summary_table[k]["optuna_safe_bc_ppo"]["acc"] for k in sp_keys]
    ax.bar(x - w, aud_y, width=w, label="审计阈值规则", color="#8c96a0", edgecolor="#333")
    ax.bar(x, def_y, width=w, label="默认 Safe-BC-PPO", color="#6c8ebf", edgecolor="#333")
    ax.bar(x + w, opt_y, width=w, label="Optuna Safe-BC-PPO", color="#c0392b", edgecolor="#333")
    for xi, dy, oy in zip(x, def_y, opt_y):
        ax.text(xi, dy + 0.6, f"{dy:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + w, oy + 0.6, f"{oy:.2f}", ha="center", fontsize=7.5, color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(sp_labels, fontsize=9)
    ax.set_ylabel("安全达标率 (%)")
    ax.set_ylim(35, 92)
    ax.set_title("(b) 留出测试集对比（6 种子均值）", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("Safe-BC-PPO 叠加 Optuna 自动超参数/奖励权重调优对照实验", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "optuna_vs_default_bc_ppo.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved optuna_bc_ppo_results.json and optuna_vs_default_bc_ppo.png", flush=True)


if __name__ == "__main__":
    main()
