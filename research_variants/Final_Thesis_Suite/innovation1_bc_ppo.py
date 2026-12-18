"""Chapter 3 (Innovation 1): Safe-Projected Imitation + PPO for Adaptive Test Revision.

Key improvements over variant C (C_BC_PPO):
1. SafeProjectedEnv wrapper eliminates train-test mismatch by applying the
   evidence-constrained safety projection during training (0% unsafe accepts
   even during exploration) with a mild projection penalty to encourage native
   safe-set compliance.
2. Warm-start Behavior Cloning (BC) from the stronger audit_threshold_rule with
   safe-set label smoothing so the policy starts at a strong baseline while
   preserving exploration entropy across alternative safe actions.
3. Cosine-decayed PPO fine-tuning learns the state-dependent trade-off between
   REVISE_CONSISTENCY and REFRESH_EVIDENCE under tight iteration budgets.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from framework.rl.safe_generation_env import GenerationAction, SafeGenerationEnv
from experiments.run_generation_policy_benchmark import _choose_action, build_scenarios


class SafeProjectedEnv(gym.Wrapper):
    """Training wrapper enforcing SafeGenerationEnv's safety projection online.

    Guarantees 0% unsafe accepts during training and removes train-test mismatch
    with `revision_ppo` evaluation. A small penalty discourages proposing
    out-of-mask actions so the actor naturally stays within the safe set.
    """

    def __init__(self, env: SafeGenerationEnv, violation_penalty: float = 0.25):
        super().__init__(env)
        self.violation_penalty = float(violation_penalty)
        self.projected_steps = 0
        self.total_steps = 0

    def step(self, action):
        proposed = int(action)
        if self.env.safe_to_accept:
            safe_action = int(GenerationAction.ACCEPT)
        else:
            safe_action = self.env.project_safe_action(proposed)
        self.total_steps += 1
        violated = safe_action != proposed
        if violated:
            self.projected_steps += 1
        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        if violated:
            reward -= self.violation_penalty
        info["proposed_action"] = proposed
        info["projected"] = violated
        return obs, float(reward), terminated, truncated, info


def collect_bc_dataset(
    seed: int,
    episodes: int = 600,
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (obs, teacher_action, allowed_mask) trajectories."""
    env = SafeGenerationEnv({"max_iterations": max_iterations})
    xs, ys, masks = [], [], []
    n_actions = env.action_space.n
    for k in range(episodes):
        obs, _ = env.reset(seed=seed * 10000 + k)
        while True:
            act = _choose_action(teacher, env, obs, env.iteration, None)
            allowed = env.allowed_actions()
            mask = np.zeros(n_actions, dtype=np.float32)
            for a in allowed:
                mask[int(a)] = 1.0
            xs.append(obs.copy())
            ys.append(int(act))
            masks.append(mask)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(masks, dtype=np.float32),
    )


def bc_warmstart(
    model: PPO,
    seed: int,
    *,
    episodes: int = 600,
    epochs: int = 12,
    lr: float = 3e-3,
    smooth_eps: float = 0.08,
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",
) -> float:
    """Imitate the teacher with safe-set label smoothing."""
    xs_np, ys_np, masks_np = collect_bc_dataset(
        seed, episodes=episodes, max_iterations=max_iterations, teacher=teacher
    )
    x = torch.as_tensor(xs_np, dtype=torch.float32)
    y = torch.as_tensor(ys_np, dtype=torch.long)
    masks = torch.as_tensor(masks_np, dtype=torch.float32)

    # Construct soft targets supported ONLY on allowed_actions
    n_actions = masks.shape[1]
    targets = torch.zeros_like(masks)
    one_hot = nn.functional.one_hot(y, num_classes=n_actions).float()
    if smooth_eps > 0.0:
        other_mask = torch.clamp(masks - one_hot, min=0.0)
        other_cnt = other_mask.sum(dim=1, keepdim=True)
        has_other = (other_cnt > 0).float()
        targets = one_hot * (1.0 - smooth_eps * has_other) + (
            other_mask / torch.clamp(other_cnt, min=1.0)
        ) * (smooth_eps * has_other)
    else:
        targets = one_hot

    gen = torch.Generator().manual_seed(seed + 1000)
    opt = torch.optim.Adam(model.policy.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for batch in perm.split(64):
            logits = model.policy.get_distribution(x[batch]).distribution.logits
            log_probs = nn.functional.log_softmax(logits, dim=-1)
            loss = -(targets[batch] * log_probs).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        preds = model.policy.get_distribution(x).mode()
        acc = float((preds == y).float().mean())
    return acc


def linear_schedule(initial_lr: float, final_lr: float = 3e-5):
    def _fn(progress_remaining: float) -> float:
        return final_lr + (initial_lr - final_lr) * progress_remaining
    return _fn


def train_variant(
    seed: int,
    *,
    use_bc: bool = True,
    use_safe_proj: bool = True,
    timesteps: int = 32768,
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",
    smooth_eps: float = 0.08,
) -> Tuple[PPO, Dict]:
    """Train one PPO variant and return (model, train_info)."""
    t0 = time.time()
    base_env = SafeGenerationEnv({"max_iterations": max_iterations})
    train_env = SafeProjectedEnv(base_env) if use_safe_proj else base_env
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=linear_schedule(3e-4, 3e-5),
        gamma=0.97,
        n_steps=256,
        batch_size=64,
        n_epochs=8,
        ent_coef=0.015,
        clip_range=0.2,
        seed=seed,
        device="cpu",
        policy_kwargs={"net_arch": [64, 64]},
    )
    bc_acc = None
    if use_bc:
        bc_acc = bc_warmstart(
            model,
            seed,
            episodes=600,
            epochs=12,
            smooth_eps=smooth_eps,
            max_iterations=max_iterations,
            teacher=teacher,
        )
    if timesteps > 0:
        model.set_random_seed(seed)
        model.learn(total_timesteps=timesteps)
    elapsed = time.time() - t0
    info = {
        "seed": seed,
        "use_bc": use_bc,
        "use_safe_proj": use_safe_proj,
        "timesteps": timesteps,
        "bc_acc": round(bc_acc, 4) if bc_acc is not None else None,
        "elapsed_s": round(elapsed, 2),
    }
    return model, info


def evaluate_scenarios(
    scenarios: List[Dict],
    policy_name: str,
    model: Optional[PPO] = None,
    *,
    max_iterations: int = 4,
) -> Dict:
    """Evaluate a policy on fixed scenarios, recording per-scenario acceptance."""
    accepted_vec = []
    unsafe_vec = []
    costs = []
    rewards = []
    iters = []
    for sc in scenarios:
        env = SafeGenerationEnv({"max_iterations": max_iterations})
        obs, _ = env.reset(seed=sc["transition_seed"], options={"state": sc["state"]})
        ep_r = 0.0
        while True:
            act = _choose_action(policy_name, env, obs, env.iteration, model)
            obs, r, term, trunc, info = env.step(act)
            ep_r += r
            if term or trunc:
                accepted_vec.append(int(info["accepted"]))
                unsafe_vec.append(int(info["unsafe_accept"]))
                costs.append(float(info["accumulated_cost"]))
                rewards.append(float(ep_r))
                iters.append(int(info["iteration"]))
                break
    n = len(scenarios)
    return {
        "n": n,
        "accepted": int(sum(accepted_vec)),
        "accept_rate_pct": round(sum(accepted_vec) / n * 100.0, 3),
        "unsafe_rate_pct": round(sum(unsafe_vec) / n * 100.0, 3),
        "avg_cost": round(float(np.mean(costs)), 4),
        "avg_reward": round(float(np.mean(rewards)), 4),
        "avg_iters": round(float(np.mean(iters)), 4),
        "accepted_vec": accepted_vec,
    }


def paired_bootstrap_ci(
    vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    """Return (mean_diff_pct, ci_low_pct, ci_high_pct) for vec_a - vec_b."""
    diff = (np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(diff.mean()), 3), round(float(lo), 3), round(float(hi), 3)


def build_shifted_scenarios(seed: int, episodes: int) -> List[Dict]:
    """Out-of-distribution harder initial states for Chapter 5 generalization."""
    rng = np.random.default_rng(seed)
    scenarios = []
    for i in range(episodes):
        # Mix of hard multi-defect + borderline evidence states
        scenarios.append(
            {
                "state": {
                    "current_iteration": 1,
                    "num_errors": int(rng.integers(1, 4)),
                    "num_warnings": int(rng.integers(1, 5)),
                    "num_hallucinations": int(rng.integers(1, 4)),
                    "coverage": float(np.clip(rng.uniform(0.55, 0.90), 0.0, 1.0)),
                    "coverage_delta": 0.0,
                    "evidence_consistency": float(np.clip(rng.uniform(0.32, 0.65), 0.0, 1.0)),
                    "accumulated_cost": 0.0,
                },
                "transition_seed": seed * 1_000_000 + i,
            }
        )
    return scenarios


def run_all():
    out_dir = Path(__file__).resolve().parent / "study_inno1"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)

    val900 = build_scenarios(20261212, 900)
    test1800 = build_scenarios(20261213, 1800)
    shift1200 = build_shifted_scenarios(20261215, 1200)

    # 1. Deterministic baselines
    baselines = {}
    for bname in ("fixed_3", "defects_first_rule", "audit_threshold_rule"):
        baselines[bname] = {
            "val900": evaluate_scenarios(val900, bname, max_iterations=4),
            "test1800": evaluate_scenarios(test1800, bname, max_iterations=4),
            "test1800_iter5": evaluate_scenarios(test1800, bname, max_iterations=5),
            "shift1200_iter4": evaluate_scenarios(shift1200, bname, max_iterations=4),
        }
        print(
            f"[Baseline] {bname:22s} | val900={baselines[bname]['val900']['accept_rate_pct']:6.2f}% "
            f"| test1800={baselines[bname]['test1800']['accept_rate_pct']:6.2f}% "
            f"| shift1200={baselines[bname]['shift1200_iter4']['accept_rate_pct']:6.2f}%",
            flush=True,
        )

    # 2. Learned variants (6 seeds each: 410..415)
    configs = {
        "plain_ppo": dict(use_bc=False, use_safe_proj=False, timesteps=32768),
        "safe_proj_ppo": dict(use_bc=False, use_safe_proj=True, timesteps=32768),
        "bc_only": dict(use_bc=True, use_safe_proj=True, timesteps=0),
        "unmasked_bc_ppo": dict(use_bc=True, use_safe_proj=False, timesteps=32768),
        "safe_bc_ppo": dict(use_bc=True, use_safe_proj=True, timesteps=32768),
    }

    seeds = list(range(410, 416))
    results = {"baselines": baselines, "variants": {}}

    for vname, cfg in configs.items():
        v_rows = []
        for seed in seeds:
            model, tinfo = train_variant(seed, **cfg)
            mpath = models_dir / f"{vname}_{seed}.zip"
            model.save(mpath)
            eval_mode = "raw_ppo" if vname == "plain_ppo" else "revision_ppo"
            r_val = evaluate_scenarios(val900, eval_mode, model, max_iterations=4)
            r_test = evaluate_scenarios(test1800, eval_mode, model, max_iterations=4)
            r_iter5 = evaluate_scenarios(test1800, eval_mode, model, max_iterations=5)
            r_shift = evaluate_scenarios(shift1200, eval_mode, model, max_iterations=4)
            v_rows.append(
                {
                    "seed": seed,
                    "train": tinfo,
                    "val900": r_val,
                    "test1800": r_test,
                    "test1800_iter5": r_iter5,
                    "shift1200_iter4": r_shift,
                }
            )
        results["variants"][vname] = v_rows
        val_mean = np.mean([r["val900"]["accept_rate_pct"] for r in v_rows])
        test_mean = np.mean([r["test1800"]["accept_rate_pct"] for r in v_rows])
        shift_mean = np.mean([r["shift1200_iter4"]["accept_rate_pct"] for r in v_rows])
        test_counts = [r["test1800"]["accepted"] for r in v_rows]
        print(
            f"[Variant ] {vname:22s} | val900={val_mean:6.2f}% | test1800={test_mean:6.2f}% "
            f"| shift1200={shift_mean:6.2f}% | counts1800={test_counts}",
            flush=True,
        )

    # 3. Paired bootstrap CIs for safe_bc_ppo vs baselines & ablations on test1800 and shift1200
    comparisons = {}
    for split in ("val900", "test1800", "test1800_iter5", "shift1200_iter4"):
        ours_mat = np.mean(
            [r[split]["accepted_vec"] for r in results["variants"]["safe_bc_ppo"]],
            axis=0,
        )
        comp_split = {}
        for bname in ("fixed_3", "defects_first_rule", "audit_threshold_rule"):
            b_vec = np.asarray(baselines[bname][split]["accepted_vec"], dtype=np.float64)
            diff, lo, hi = paired_bootstrap_ci(ours_mat, b_vec)
            comp_split[f"vs_{bname}"] = {"diff_pct": diff, "ci95": [lo, hi]}
        for vname in ("plain_ppo", "safe_proj_ppo", "bc_only", "unmasked_bc_ppo"):
            v_mat = np.mean(
                [r[split]["accepted_vec"] for r in results["variants"][vname]],
                axis=0,
            )
            diff, lo, hi = paired_bootstrap_ci(ours_mat, v_mat)
            comp_split[f"vs_{vname}"] = {"diff_pct": diff, "ci95": [lo, hi]}
        comparisons[split] = comp_split

    # Strip large accepted_vec before saving JSON summary
    def strip_vecs(obj):
        if isinstance(obj, dict):
            return {k: strip_vecs(v) for k, v in obj.items() if k != "accepted_vec"}
        if isinstance(obj, list):
            return [strip_vecs(v) for v in obj]
        return obj

    summary = {
        "seeds": seeds,
        "baselines": strip_vecs(baselines),
        "variants": strip_vecs(results["variants"]),
        "paired_comparisons": comparisons,
    }
    (out_dir / "innovation1_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Paired 95% Bootstrap CI (safe_bc_ppo minus comparator, pct pts) ===")
    for split, cdict in comparisons.items():
        print(f"  [{split}]")
        for k, v in cdict.items():
            print(f"    {k:26s}: {v['diff_pct']:+.3f}  CI95={v['ci95']}")


if __name__ == "__main__":
    run_all()
