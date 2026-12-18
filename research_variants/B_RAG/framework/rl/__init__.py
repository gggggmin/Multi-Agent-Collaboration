"""强化学习与自愈调度模块

包含以下子模块（唯一实现入口，避免重复定义）：
  1. SafeGenerationEnv / RewardWeights / GenerationController: 带安全约束的多轮用例修订与奖励权重配置（PPO）
  2. ContextualHealingBandit / HealingStrategySelector / budgeted_healing: 成本敏感单脚本修复策略选择 + 共享预算迁移调度
  3. TestCasePrioritizer (RCP-TCP): 按覆盖、风险、历史失败率和成本排序用例
  4. AGSEnvironment / AGSTrainer / HSSBandit: 早期基线模块（保留兼容）
"""
from .ags_environment import AGSEnvironment
from .ags_trainer import AGSTrainer
from .budgeted_healing import (
    POLICIES as HEALING_BUDGET_POLICIES,
    repair_batch,
    target_only_valid,
    valid_repair,
)
from .hss_bandit import HSSBandit
from .contextual_healing_bandit import (
    ContextualHealingBandit,
    HealingContextEncoder,
    HealingStrategySelector,
    cost_sensitive_healing_reward,
)
from .safe_generation_env import GenerationAction, RewardWeights, SafeGenerationEnv
from .test_prioritizer import PrioritizationWeights, TestCasePrioritizer

__all__ = [
    "AGSEnvironment",
    "AGSTrainer",
    "HSSBandit",
    "HEALING_BUDGET_POLICIES",
    "repair_batch",
    "valid_repair",
    "target_only_valid",
    "ContextualHealingBandit",
    "HealingContextEncoder",
    "HealingStrategySelector",
    "cost_sensitive_healing_reward",
    "GenerationAction",
    "RewardWeights",
    "SafeGenerationEnv",
    "PrioritizationWeights",
    "TestCasePrioritizer",
]
