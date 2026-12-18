"""Optuna 超参数调优：自动确定 SafeGenerationEnv 奖励函数的指标权重。

原奖励函数中的权重（成功奖励、覆盖率权重、成本权重、不安全接受惩罚……）由人工设定。
本脚本把它们视为 PPO 训练信号的超参数，用 Optuna (TPE / NSGA-II) 搜索。

为避免"循环评价"，调参目标 **不使用被调的奖励本身**，而是与权重无关的外部任务指标：
    utility = 安全接受率 − λ_unsafe · 不安全接受率 − λ_cost · 平均修订成本
（多目标模式下直接以 [接受率↑, 不安全接受率↓, 平均成本↓] 求 Pareto 前沿。）

为避免"测试集泄漏"，调参只在独立的验证场景（seed=20261127）上进行；
最终在基准测试场景（seed=20260929，与 run_generation_policy_benchmark 相同）上
对比"人工权重 vs 调优权重"。

用法示例：
    python experiments/tune_reward_weights.py --n-trials 40
    python experiments/tune_reward_weights.py --mode multi --n-trials 60 --space full
    python experiments/run_generation_policy_benchmark.py \
        --reward-weights experiments/results/reward_tuning/best_reward_weights.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR  # noqa: E402
from framework.rl.safe_generation_env import RewardWeights  # noqa: E402
from run_generation_policy_benchmark import (  # noqa: E402
    build_scenarios,
    evaluate_policy,
    train_ppo,
)

VALIDATION_SCENARIO_SEED = 20261127  # 调参专用，不与测试/分布偏移场景重叠
TEST_SCENARIO_SEED = 20260929  # 与 run_generation_policy_benchmark 一致
TUNING_TRAIN_SEED_OFFSET = 1000  # 调参用 PPO 种子与最终评估种子 (0..N-1) 错开

# 名称: (下界, 上界)。默认值均落在区间内，人工权重作为第一个 trial 作为基线。
CORE_SPACE: Dict[str, Tuple[float, float]] = {
    "success_reward": (5.0, 40.0),
    "accept_coverage": (0.0, 16.0),
    "accept_evidence": (0.0, 8.0),
    "cost_weight": (0.1, 4.0),
    "unsafe_accept_penalty": (-60.0, -5.0),
    "step_coverage_gain": (0.0, 16.0),
    "step_error_fix": (0.0, 6.0),
    "max_iter_penalty": (0.0, 30.0),
}
FULL_SPACE: Dict[str, Tuple[float, float]] = {
    **CORE_SPACE,
    "unsafe_error": (0.0, 8.0),
    "unsafe_hallucination": (0.0, 8.0),
    "unsafe_coverage_gap": (0.0, 10.0),
    "step_hallucination_fix": (0.0, 6.0),
    "step_warning_fix": (0.0, 2.0),
    "step_evidence_gain": (0.0, 8.0),
    "max_iter_error": (0.0, 4.0),
    "max_iter_hallucination": (0.0, 4.0),
}
SPACES = {"core": CORE_SPACE, "full": FULL_SPACE}


def task_utility(metrics: Dict, unsafe_penalty: float, cost_penalty: float) -> float:
    """与奖励权重无关的外部任务效用（越大越好）。"""
    return (
        metrics["accept_rate_pct"] / 100.0
        - unsafe_penalty * metrics["unsafe_accept_rate_pct"] / 100.0
        - cost_penalty * metrics["avg_cost"]
    )


def suggest_weights(trial: optuna.Trial, space: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    sampled = {name: trial.suggest_float(name, low, high) for name, (low, high) in space.items()}
    return RewardWeights.from_mapping(sampled).to_dict()  # 未搜索的维度保持默认值


def train_and_evaluate(
    weights: Dict[str, float],
    seeds: List[int],
    timesteps: int,
    scenarios: List[Dict],
    policy: str,
    trial: Optional[optuna.Trial] = None,
    utility_kwargs: Optional[Dict] = None,
) -> List[Dict]:
    rows = []
    for step, seed in enumerate(seeds):
        model, _ = train_ppo(seed=seed, timesteps=timesteps, reward_weights=weights)
        metrics = evaluate_policy(policy, model, scenarios)
        rows.append(metrics)
        if trial is not None and utility_kwargs is not None:
            running = statistics.mean(task_utility(r, **utility_kwargs) for r in rows)
            trial.report(running, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return rows


def _mean(rows: List[Dict], key: str) -> float:
    return statistics.mean(float(r[key]) for r in rows)


def summarize(rows: List[Dict], utility_kwargs: Dict) -> Dict:
    utilities = [task_utility(r, **utility_kwargs) for r in rows]
    return {
        "utility_mean": round(statistics.mean(utilities), 6),
        "utility_std": round(statistics.pstdev(utilities), 6),
        "accept_rate_pct": round(_mean(rows, "accept_rate_pct"), 4),
        "unsafe_accept_rate_pct": round(_mean(rows, "unsafe_accept_rate_pct"), 4),
        "max_iteration_failure_rate_pct": round(_mean(rows, "max_iteration_failure_rate_pct"), 4),
        "avg_iterations": round(_mean(rows, "avg_iterations"), 4),
        "avg_cost": round(_mean(rows, "avg_cost"), 4),
        "avg_final_coverage": round(_mean(rows, "avg_final_coverage"), 4),
        "avg_reward_default_weights": round(_mean(rows, "avg_reward"), 4),
    }


def build_study(args, storage: Optional[str]) -> optuna.Study:
    if args.mode == "single":
        return optuna.create_study(
            study_name=args.study_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=args.sampler_seed, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0),
        )
    return optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        load_if_exists=True,
        directions=["maximize", "minimize", "minimize"],  # 接受率, 不安全接受率, 成本
        sampler=optuna.samplers.NSGAIISampler(seed=args.sampler_seed),
    )


def pick_best_trial(study: optuna.Study, mode: str) -> optuna.trial.FrozenTrial:
    if mode == "single":
        return study.best_trial
    # 多目标：在 Pareto 前沿中按外部效用挑选一个折中解
    return max(study.best_trials, key=lambda t: t.user_attrs["utility_mean"])


def run(args) -> Dict:
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    storage = args.storage or f"sqlite:///{(output_dir / 'reward_tuning.db').as_posix()}"
    space = SPACES[args.space]
    utility_kwargs = {"unsafe_penalty": args.unsafe_penalty, "cost_penalty": args.cost_penalty}
    val_scenarios = build_scenarios(seed=VALIDATION_SCENARIO_SEED, episodes=args.val_episodes)
    tuning_seeds = [TUNING_TRAIN_SEED_OFFSET + i for i in range(args.seeds_per_trial)]

    def objective(trial: optuna.Trial):
        weights = suggest_weights(trial, space)
        rows = train_and_evaluate(
            weights,
            tuning_seeds,
            args.timesteps,
            val_scenarios,
            args.eval_policy,
            trial=trial if args.mode == "single" else None,
            utility_kwargs=utility_kwargs,
        )
        summary = summarize(rows, utility_kwargs)
        for key, value in summary.items():
            trial.set_user_attr(key, value)
        if args.mode == "single":
            return summary["utility_mean"]
        return (
            summary["accept_rate_pct"],
            summary["unsafe_accept_rate_pct"],
            summary["avg_cost"],
        )

    study = build_study(args, storage)
    if not study.trials:
        # 人工权重作为基线 trial，保证调优结果至少不差于人工设定（在验证集上）
        default = RewardWeights().to_dict()
        study.enqueue_trial({name: default[name] for name in space})

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    start = time.time()
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=args.n_jobs,
        show_progress_bar=args.progress,
    )
    tuning_seconds = time.time() - start

    best = pick_best_trial(study, args.mode)
    best_weights = RewardWeights.from_mapping(
        {name: best.params[name] for name in space}
    ).to_dict()
    default_weights = RewardWeights().to_dict()

    importances = {}
    if args.mode == "single":
        try:
            importances = {
                k: round(v, 6) for k, v in optuna.importance.get_param_importances(study).items()
            }
        except Exception as exc:  # 样本过少等情况
            importances = {"error": str(exc)}

    # ---- 在独立测试场景上做最终对比：人工权重 vs 调优权重 ----
    final = {}
    if args.final_seeds > 0:
        test_scenarios = build_scenarios(seed=TEST_SCENARIO_SEED, episodes=args.test_episodes)
        final_seeds = list(range(args.final_seeds))
        for label, weights in (("manual_default", default_weights), ("optuna_tuned", best_weights)):
            final[label] = {}
            for policy in sorted({args.eval_policy, "raw_ppo", "safe_ppo", "revision_ppo"}):
                rows = []
                for seed in final_seeds:
                    model, _ = train_ppo(seed=seed, timesteps=args.final_timesteps, reward_weights=weights)
                    rows.append(evaluate_policy(policy, model, test_scenarios))
                final[label][policy] = summarize(rows, utility_kwargs)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    report = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "method": "optuna_reward_weight_tuning",
        "settings": {
            "mode": args.mode,
            "sampler": "TPE(multivariate)+MedianPruner" if args.mode == "single" else "NSGA-II",
            "search_space": {k: list(v) for k, v in space.items()},
            "eval_policy": args.eval_policy,
            "objective": (
                "accept_rate - unsafe_penalty*unsafe_rate - cost_penalty*avg_cost"
                if args.mode == "single"
                else "pareto[accept_rate max, unsafe_rate min, avg_cost min]"
            ),
            **utility_kwargs,
            "n_trials_requested": args.n_trials,
            "seeds_per_trial": args.seeds_per_trial,
            "timesteps_per_seed": args.timesteps,
            "validation_scenario_seed": VALIDATION_SCENARIO_SEED,
            "validation_episodes": args.val_episodes,
            "test_scenario_seed": TEST_SCENARIO_SEED,
            "test_episodes": args.test_episodes,
            "final_seeds": args.final_seeds,
            "storage": storage,
            "study_name": args.study_name,
        },
        "tuning_seconds": round(tuning_seconds, 2),
        "n_trials_total": len(study.trials),
        "n_trials_complete": len(complete),
        "n_trials_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "default_weights": default_weights,
        "best_weights": best_weights,
        "best_trial": {"number": best.number, "validation": dict(best.user_attrs)},
        "baseline_trial_validation": dict(study.trials[0].user_attrs) if study.trials else {},
        "param_importances": importances,
        "final_test_comparison": final,
        "trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "params": t.params,
                "values": t.values,
                "validation": dict(t.user_attrs),
            }
            for t in study.trials
        ],
    }

    stamped = output_dir / f"reward_tuning_{report['run_id']}.json"
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    stamped.write_text(payload, encoding="utf-8")
    (output_dir / "reward_tuning_latest.json").write_text(payload, encoding="utf-8")
    (output_dir / "best_reward_weights.json").write_text(
        json.dumps(
            {
                "reward_weights": best_weights,
                "source": f"optuna:{args.study_name}#trial{best.number}",
                "validation": dict(best.user_attrs),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[reward-tuning] report={stamped}")
    print(f"[reward-tuning] trials complete={len(complete)} pruned={report['n_trials_pruned']}")
    print("weight\tmanual\ttuned")
    for name in space:
        print(f"{name}\t{default_weights[name]:.3f}\t{best_weights[name]:.3f}")
    if final:
        print("\n[test] label\tpolicy\tutility\taccept%\tunsafe%\tavg_cost\tavg_iter")
        for label, per_policy in final.items():
            for policy, m in per_policy.items():
                print(
                    f"{label}\t{policy}\t{m['utility_mean']:.4f}\t{m['accept_rate_pct']:.2f}\t"
                    f"{m['unsafe_accept_rate_pct']:.2f}\t{m['avg_cost']:.3f}\t{m['avg_iterations']:.2f}"
                )
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("single", "multi"), default="single")
    parser.add_argument("--space", choices=tuple(SPACES), default="core")
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=None, help="总调参时长上限（秒）")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seeds-per-trial", type=int, default=2)
    parser.add_argument("--timesteps", type=int, default=15_000)
    parser.add_argument("--val-episodes", type=int, default=300)
    parser.add_argument(
        "--eval-policy",
        choices=("raw_ppo", "safe_ppo", "revision_ppo"),
        default="safe_ppo",
        help="调参时用于评价的策略（raw_ppo 对奖励设计最敏感）",
    )
    parser.add_argument("--unsafe-penalty", type=float, default=2.0)
    parser.add_argument("--cost-penalty", type=float, default=0.05)
    parser.add_argument("--final-seeds", type=int, default=3, help="0 表示跳过测试集对比")
    parser.add_argument("--final-timesteps", type=int, default=15_000)
    parser.add_argument("--test-episodes", type=int, default=500)
    parser.add_argument("--sampler-seed", type=int, default=42)
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--storage", default=None, help="默认 sqlite 文件，可断点续跑")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "reward_tuning")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    if args.study_name is None:
        args.study_name = f"safe_gen_reward_{args.mode}_{args.space}_{args.eval_policy}"
    return args


if __name__ == "__main__":
    run(parse_args())
