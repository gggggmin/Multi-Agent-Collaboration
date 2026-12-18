"""Automated verification tests for Final_Thesis_Suite (Chapters 3-5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
for p in (str(SUITE_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from framework.rl.safe_generation_env import GenerationAction, SafeGenerationEnv
from innovation1_bc_ppo import SafeProjectedEnv, bc_warmstart, evaluate_scenarios
from innovation2_intent_voi import IntentVOIBandit, dispatch_intent_voi, extract_intent_features
from experiments.run_healing_scheduler_study import evaluator, make_fault_set
from stable_baselines3 import PPO


def test_safe_projected_env_blocks_unsafe_accept():
    base = SafeGenerationEnv({"max_iterations": 4})
    env = SafeProjectedEnv(base, violation_penalty=0.25)
    env.reset(
        seed=1,
        options={
            "state": {
                "current_iteration": 1,
                "num_errors": 2,
                "num_warnings": 1,
                "num_hallucinations": 1,
                "coverage": 0.60,
                "coverage_delta": 0.0,
                "evidence_consistency": 0.40,
                "accumulated_cost": 0.0,
            }
        },
    )
    _, _, terminated, _, info = env.step(int(GenerationAction.ACCEPT))
    assert not terminated
    assert not info["unsafe_accept"]
    assert info["projected"] is True
    assert info["action"] != int(GenerationAction.ACCEPT)


def test_bc_warmstart_reaches_high_teacher_agreement():
    env = SafeProjectedEnv(SafeGenerationEnv({"max_iterations": 4}))
    model = PPO("MlpPolicy", env, seed=7, device="cpu", policy_kwargs={"net_arch": [64, 64]})
    acc = bc_warmstart(model, seed=7, episodes=300, epochs=15, smooth_eps=0.05)
    assert acc >= 0.88


def test_intent_voi_bandit_respects_budget_and_no_leakage():
    tasks = make_fault_set(1234, 40, 6, family_structured=True, spurious_rate=0.35)
    res = dispatch_intent_voi(tasks, budget=10, seed=1234, evaluate_fn=evaluator, variant="full")
    assert res["spent"] <= 10.0
    assert res["calls"] <= 10
    assert res["spurious_accepted"] == 0
    assert res["true_valid_repairs"] == res["believed_repairs"]


def test_intent_voi_bandit_rejects_invalid_inputs():
    tasks = make_fault_set(42, 10, 4, family_structured=True, spurious_rate=0.2)
    with pytest.raises(ValueError):
        dispatch_intent_voi(tasks, budget=-1, seed=0, evaluate_fn=evaluator)
    bad_tasks = [dict(t, cost=0.0) for t in tasks]
    vecs = [np.zeros(16) for _ in tasks]
    with pytest.raises(ValueError):
        IntentVOIBandit(bad_tasks, vecs, seed=0, budget=5)


def test_intent_voi_bandit_rejects_invalid_feedback_and_duplicates():
    tasks = make_fault_set(77, 6, 3, family_structured=True, spurious_rate=0.2)
    vecs = [np.zeros(16) for _ in tasks]
    b = IntentVOIBandit(tasks, vecs, seed=0, budget=4)
    with pytest.raises(ValueError):
        b.observe_pair(0, passed=False, valid=True)
    b.observe_pair(0, passed=True, valid=True)
    with pytest.raises(ValueError):
        b.observe_pair(0, passed=True, valid=True)


def test_intent_features_shape_and_range():
    t = {
        "source": "assert page.locator('#x').is_visible()\nassert a == b\n",
        "diagnosis": {"category": "assertion", "traceback": "strict mode violation"},
    }
    f = extract_intent_features(t)
    assert len(f) == 8
    assert all(0.0 <= v <= 1.0 for v in f)
