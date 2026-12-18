"""
第三章（创新一）完整代码（中文详细注释版）：
基于“模仿学习（BC）+ 安全约束强化学习（Safe-PPO）”的测试用例自适应修订方法。

整体流程一览：
  【步骤 1】SafeProjectedEnv     ：给模拟器装“教练副刹车”（训练期安全动作投影，保证 0% 不安全接受）
  【步骤 2】collect_bc_dataset   ：让老司机（审计阈值规则）先做 600 道模拟题，抄成习题册
  【步骤 3】bc_warmstart         ：安全集 8% 标签平滑 + 监督学习刷题 12 遍（行为克隆预热）
  【步骤 4】train_variant        ：先 BC 预热，再让 PPO 自己试玩 32,768 步微调，练出聪明大脑
  【步骤 5】evaluate_scenarios   ：冻住大脑，在固定闭卷考卷上考试（算达标率、不安全率、成本、奖励）
  【步骤 6】paired_bootstrap_ci  ：配对自助法算 95% 置信区间（检验是否统计显著赢过对手）
  【步骤 7】run_all              ：主入口——跑完 3 个基线 + 5 个消融变体（各 6 种子）并保存模型与结果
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


# =============================================================================
# 【步骤 1】训练期安全投影包装器（相当于教练脚下的“副刹车”）
# 作用：把原模拟器包一层。训练时，只要神经网络敢按不安全的按钮（比如没达标就点“接受”），
#      立刻拦截并投影成合法的安全动作，同时轻扣 0.25 分提醒它下次别乱按。
#      这样训练期和考试期动作空间完全一致，且保证 0% 不安全接受。
# =============================================================================
class SafeProjectedEnv(gym.Wrapper):
    def __init__(self, env: SafeGenerationEnv, violation_penalty: float = 0.25):
        super().__init__(env)
        self.violation_penalty = float(violation_penalty)  # 越界轻惩罚
        self.projected_steps = 0                           # 统计被拦截了多少次
        self.total_steps = 0

    def step(self, action):
        proposed = int(action)  # 神经网络原本想按的按钮（0~4）
        # 如果当前已经全指标达标，直接按 0（接受）通关；否则投影到安全动作集
        if self.env.safe_to_accept:
            safe_action = int(GenerationAction.ACCEPT)
        else:
            safe_action = self.env.project_safe_action(proposed)

        self.total_steps += 1
        violated = safe_action != proposed  # 是否触发了“副刹车”
        if violated:
            self.projected_steps += 1

        # 用纠正后的安全动作去推进模拟器
        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        if violated:
            reward -= self.violation_penalty  # 轻扣一点分，引导网络自己学会待在安全区

        info["proposed_action"] = proposed
        info["projected"] = violated
        return obs, float(reward), terminated, truncated, info


# =============================================================================
# 【步骤 2】收集模仿学习习题册（让老司机先玩 600 局）
# 作用：记录每一步的 (8维体检状态 obs, 老司机选的按钮 act, 此刻合法按钮掩码 mask)
# =============================================================================
def collect_bc_dataset(
    seed: int,
    episodes: int = 600,
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",  # 老司机 = 审计阈值规则
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    env = SafeGenerationEnv({"max_iterations": max_iterations})
    xs, ys, masks = [], [], []
    n_actions = env.action_space.n  # 共 5 个按钮 (0~4)

    for k in range(episodes):
        obs, _ = env.reset(seed=seed * 10000 + k)  # 出题机随机出一道新题
        while True:
            # 问老司机：看到当前局面，你会按几号按钮？
            act = _choose_action(teacher, env, obs, env.iteration, None)
            # 查一下此刻哪些按钮属于安全集合（写成 0/1 掩码，如 [0,0,1,0,1]）
            allowed = env.allowed_actions()
            mask = np.zeros(n_actions, dtype=np.float32)
            for a in allowed:
                mask[int(a)] = 1.0

            xs.append(obs.copy())  # 存题干（8 个 0~1 小数）
            ys.append(int(act))    # 存老司机答案（0~4）
            masks.append(mask)     # 存合法按钮掩码

            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(masks, dtype=np.float32),
    )


# =============================================================================
# 【步骤 3】行为克隆预热（带 8% 安全集标签平滑的监督学习）
# 作用：拿步骤 2 抄好的 600 局习题册，让 PPO 神经网络刷 12 遍，把初始随机权重
#      先练到老司机的高水准，同时留 8% 概率给安全集里的其他合法按钮（保持好奇心）。
# =============================================================================
def bc_warmstart(
    model: PPO,
    seed: int,
    *,
    episodes: int = 600,
    epochs: int = 12,       # 整本习题册刷 12 遍
    lr: float = 3e-3,
    smooth_eps: float = 0.08,  # 8% 安全集平滑概率
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",
) -> float:
    # 3.1 收集老司机示范数据，并转成 PyTorch 张量
    xs_np, ys_np, masks_np = collect_bc_dataset(
        seed, episodes=episodes, max_iterations=max_iterations, teacher=teacher
    )
    # 【PyTorch 知识点 1：张量 Tensor】把普通 NumPy 数组变成 PyTorch 张量，形状如 x:(1800, 8)
    x = torch.as_tensor(xs_np, dtype=torch.float32)
    y = torch.as_tensor(ys_np, dtype=torch.long)
    masks = torch.as_tensor(masks_np, dtype=torch.float32)

    # 3.2 构造“安全集软标签”：92% 给老司机答案，8% 均分给安全集里其余合法按钮，不安全按钮严格为 0%
    n_actions = masks.shape[1]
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

    # 3.3 监督学习刷题更新 PPO 策略网络的 5,000 个权重
    gen = torch.Generator().manual_seed(seed + 1000)
    # 【PyTorch 知识点 4：优化器】Adam 负责按梯度去拧动 model.policy 里的 5,000 个权重
    opt = torch.optim.Adam(model.policy.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)  # 每轮把题目顺序打乱
        for batch in perm.split(64):                  # 每次抽 64 道题，x[batch] 形状为 (64, 8)
            logits = model.policy.get_distribution(x[batch]).distribution.logits
            log_probs = nn.functional.log_softmax(logits, dim=-1)
            # 【PyTorch 知识点 3：损失函数 Loss】多选一交叉熵，衡量“网络猜的”和“软标准答案”差多远
            loss = -(targets[batch] * log_probs).sum(dim=-1).mean()
            # 【PyTorch 知识点 4：训练 4 件套黄金模板】清梯度 -> 算梯度 -> 改权重
            opt.zero_grad()  # ① 清空上一批题留下的旧梯度
            loss.backward()  # ② 自动求导：算出 5,000 个权重各自该往哪调
            opt.step()       # ③ Adam 真正把权重改掉一点点

    # 3.4 检查预热后与老司机的动作吻合率（通常 > 95%）
    # 【PyTorch 知识点 5：推理模式 torch.no_grad()】现在只考试不改权重，关掉求导省内存提速
    with torch.no_grad():
        preds = model.policy.get_distribution(x).mode()
        acc = float((preds == y).float().mean())
    return acc


# 学习率线性衰减函数：训练初期步子大一点（3e-4），后期慢慢收小（3e-5）让策略更稳
def linear_schedule(initial_lr: float, final_lr: float = 3e-5):
    def _fn(progress_remaining: float) -> float:
        return final_lr + (initial_lr - final_lr) * progress_remaining
    return _fn


# =============================================================================
# 【步骤 4】训练一个完整变体（先 BC 预热 → 再 PPO 强化学习微调）
# =============================================================================
def train_variant(
    seed: int,
    *,
    use_bc: bool = True,         # 是否开启行为克隆预热（消融开关）
    use_safe_proj: bool = True,  # 是否开启训练期安全投影（消融开关）
    timesteps: int = 32768,      # PPO 试玩总步数（= 128 轮 × 每轮 256 步）
    max_iterations: int = 4,
    teacher: str = "audit_threshold_rule",
    smooth_eps: float = 0.08,
) -> Tuple[PPO, Dict]:
    t0 = time.time()
    base_env = SafeGenerationEnv({"max_iterations": max_iterations})
    train_env = SafeProjectedEnv(base_env) if use_safe_proj else base_env

    # 4.1 创建 PPO 智能体（2层全连接网络 [64, 64]，纯 CPU 运行）
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=linear_schedule(3e-4, 3e-5),
        gamma=0.97,          # 折扣因子：鼓励早点通关
        n_steps=256,         # 每攒 256 步试玩经验，复盘更新一次
        batch_size=64,
        n_epochs=8,
        ent_coef=0.015,      # 熵系数：保留适度探索
        clip_range=0.2,      # PPO 核心限速器：单次概率更新幅度不超过 ±20%
        seed=seed,
        device="cpu",
        policy_kwargs={"net_arch": [64, 64]},
    )

    # 4.2 先行为克隆预热（站上老司机肩膀）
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

    # 4.3 再 PPO 强化学习微调（自己进模拟器刷 32,768 步，悟出超越老司机的走法）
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


# =============================================================================
# 【步骤 5】闭卷考试（在固定场景上评估模型或规则）
# =============================================================================
def evaluate_scenarios(
    scenarios: List[Dict],
    policy_name: str,
    model: Optional[PPO] = None,
    *,
    max_iterations: int = 4,
) -> Dict:
    accepted_vec, unsafe_vec, costs, rewards, iters = [], [], [], [], []
    for sc in scenarios:
        env = SafeGenerationEnv({"max_iterations": max_iterations})
        # 锁死初始状态和每步随机种子，保证所有算法考完全相同的卷子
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


# =============================================================================
# 【步骤 6】配对 Bootstrap 95% 置信区间检验（10,000 次重抽样）
# 判断标准：若区间 [lo, hi] 全部 > 0（不包含 0），则统计显著优于对手
# =============================================================================
def paired_bootstrap_ci(
    vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    diff = (np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(diff.mean()), 3), round(float(lo), 3), round(float(hi), 3)


# 构造分布偏移超纲难题集（高缺陷 + 临界证据，检验泛化能力）
def build_shifted_scenarios(seed: int, episodes: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    scenarios = []
    for i in range(episodes):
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


# =============================================================================
# 【步骤 7】主实验入口：统一跑完 3 个基线 + 5 个学习变体（各 6 种子）并保存 .zip 与 JSON
# =============================================================================
def run_all():
    out_dir = Path(__file__).resolve().parent / "study_inno1"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)

    # 准备 3 套完全独立的固定闭卷考卷（训练时绝不接触）
    val900 = build_scenarios(20261212, 900)
    test1800 = build_scenarios(20261213, 1800)
    shift1200 = build_shifted_scenarios(20261215, 1200)

    # 7.1 先考 3 个手工规则基线
    baselines = {}
    for bname in ("fixed_3", "defects_first_rule", "audit_threshold_rule"):
        baselines[bname] = {
            "val900": evaluate_scenarios(val900, bname, max_iterations=4),
            "test1800": evaluate_scenarios(test1800, bname, max_iterations=4),
            "test1800_iter5": evaluate_scenarios(test1800, bname, max_iterations=5),
            "shift1200_iter4": evaluate_scenarios(shift1200, bname, max_iterations=4),
        }

    # 7.2 训练并考试 5 个消融/完整变体（每个变体独立跑 6 个训练种子 410~415）
    configs = {
        "plain_ppo": dict(use_bc=False, use_safe_proj=False, timesteps=32768),       # 裸 PPO
        "safe_proj_ppo": dict(use_bc=False, use_safe_proj=True, timesteps=32768),    # 去 BC 消融
        "bc_only": dict(use_bc=True, use_safe_proj=True, timesteps=0),               # 去 PPO 消融
        "unmasked_bc_ppo": dict(use_bc=True, use_safe_proj=False, timesteps=32768),  # 去训练投影消融
        "safe_bc_ppo": dict(use_bc=True, use_safe_proj=True, timesteps=32768),       # 本文完整方法
    }

    seeds = list(range(410, 416))
    results = {"baselines": baselines, "variants": {}}

    for vname, cfg in configs.items():
        v_rows = []
        for seed in seeds:
            model, tinfo = train_variant(seed, **cfg)
            model.save(models_dir / f"{vname}_{seed}.zip")  # 保存模型权重为 .zip
            eval_mode = "raw_ppo" if vname == "plain_ppo" else "revision_ppo"
            v_rows.append(
                {
                    "seed": seed,
                    "train": tinfo,
                    "val900": evaluate_scenarios(val900, eval_mode, model, max_iterations=4),
                    "test1800": evaluate_scenarios(test1800, eval_mode, model, max_iterations=4),
                    "test1800_iter5": evaluate_scenarios(test1800, eval_mode, model, max_iterations=5),
                    "shift1200_iter4": evaluate_scenarios(shift1200, eval_mode, model, max_iterations=4),
                }
            )
        results["variants"][vname] = v_rows

    # 7.3 计算本文 safe_bc_ppo 相对所有对手的配对 95% 置信区间并保存 JSON
    comparisons = {}
    for split in ("val900", "test1800", "test1800_iter5", "shift1200_iter4"):
        ours_mat = np.mean([r[split]["accepted_vec"] for r in results["variants"]["safe_bc_ppo"]], axis=0)
        comp_split = {}
        for bname in ("fixed_3", "defects_first_rule", "audit_threshold_rule"):
            b_vec = np.asarray(baselines[bname][split]["accepted_vec"], dtype=np.float64)
            diff, lo, hi = paired_bootstrap_ci(ours_mat, b_vec)
            comp_split[f"vs_{bname}"] = {"diff_pct": diff, "ci95": [lo, hi]}
        for vname in ("plain_ppo", "safe_proj_ppo", "bc_only", "unmasked_bc_ppo"):
            v_mat = np.mean([r[split]["accepted_vec"] for r in results["variants"][vname]], axis=0)
            diff, lo, hi = paired_bootstrap_ci(ours_mat, v_mat)
            comp_split[f"vs_{vname}"] = {"diff_pct": diff, "ci95": [lo, hi]}
        comparisons[split] = comp_split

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


if __name__ == "__main__":
    run_all()
