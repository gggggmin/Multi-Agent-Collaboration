"""Allocate a shared LLM repair budget after applying the same local rules.

Policies
--------
fifo              arrival order (baseline)
greedy            LinUCB mean only (alpha = 0), ablation of the exploration term
budgeted_linucb   original LinUCB ranking with a fixed alpha
budget_aware      alpha shrinks as the remaining call budget shrinks
transfer          LinUCB + kernel transfer of feedback between similar faults
budget_transfer   budget-aware alpha + transfer (proposed scheduler)

Transfer: faults from the same page template / functional scenario tend to be
repaired equally well (or badly) by the model.  Feedback from an already tried
fault therefore shifts the score of similar pending faults.
"""

from __future__ import annotations

import numpy as np

from framework.rl.contextual_healing_bandit import HealingStrategySelector


LOCAL_RULES = {"locator": "rule_locator", "timeout": "rule_timeout"}
POLICIES = ("fifo", "greedy", "budgeted_linucb", "budget_aware", "transfer", "budget_transfer")
LLM = "llm_rewrite"


def valid_repair(result):
    """Strict acceptance: target + contract + regression, and not spurious."""
    if result.get("spurious") is True:
        return False
    return all(result.get(key) is True for key in (
        "target_passed", "contract_preserved", "regression_passed",
    ))


def target_only_valid(result):
    """Naive acceptance used as an ablation: the retest merely went green."""
    return result.get("target_passed") is True


def _family(task):
    return task.get("family", task.get("scenario"))


def _similarity(vec_a, fam_a, vec_b, fam_b, power=4):
    norm = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    cosine = float(vec_a @ vec_b) / norm if norm else 0.0
    sim = max(cosine, 0.0) ** power
    if fam_a is not None and fam_a == fam_b:
        sim = max(sim, 1.0)
    return sim


def _transfer_bonus(vector, family, observed, weight):
    if not observed:
        return 0.0
    mean_reward = sum(r for _, _, r in observed) / len(observed)
    num = den = 0.0
    for vec, fam, reward in observed:
        sim = _similarity(vector, family, vec, fam)
        num += sim * (reward - mean_reward)
        den += sim
    return weight * num / (den + 1.0)


def repair_batch(
    tasks,
    evaluate,
    budget,
    *,
    policy,
    alpha=0.6,
    alpha_floor=0.15,
    transfer_weight=0.5,
    validator=valid_repair,
    reward_fn=None,
):
    """Evaluate only selected actions, charging the budget for failed calls too.

    Tasks have a diagnosis and source (optionally a ``family``/``scenario``
    key).  The evaluator returns independent evidence for the proposed patch.
    Unresolved tasks consume at most one LLM request each.  The original task
    order breaks priority ties.

    ``validator`` decides what counts as a repair; ``reward_fn(check, passed)``
    gives the bandit feedback (default: 1 / 0).
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("The repair budget must be a nonnegative integer")
    if policy not in POLICIES:
        raise ValueError(f"Unknown budget policy: {policy}")
    selector = HealingStrategySelector(allow_llm=True)
    selector.bandit.alpha = 0.0 if policy == "greedy" else float(alpha)
    budget_aware = policy in ("budget_aware", "budget_transfer")
    use_transfer = policy in ("transfer", "budget_transfer")
    learns = policy != "fifo"
    results = [{"attempts": [], "valid_repair": False} for _ in tasks]
    pending = []

    for i, (task, result) in enumerate(zip(tasks, results)):
        strategy = LOCAL_RULES.get(task["diagnosis"]["category"])
        if strategy:
            check = evaluate(task, strategy)
            result["attempts"].append({"strategy": strategy, **check})
            result["valid_repair"] = validator(check)
        if not result["valid_repair"]:
            vector = selector.context(task["diagnosis"], task["source"], 1 + bool(strategy))
            pending.append((i, vector))

    horizon = max(min(budget, len(pending)), 1)
    observed = []
    calls = 0
    while pending and calls < budget:
        index = 0
        if learns:
            if budget_aware:
                remaining = (horizon - calls) / horizon
                selector.bandit.alpha = float(alpha) * (alpha_floor + (1 - alpha_floor) * remaining)

            def score(j):
                i, vec = pending[j]
                value = selector.bandit.score_strategies(vec, (LLM,))[LLM]
                if use_transfer:
                    value += _transfer_bonus(vec, _family(tasks[i]), observed, transfer_weight)
                return value

            index = max(range(len(pending)), key=score)
        i, vector = pending.pop(index)
        calls += 1
        check = evaluate(tasks[i], LLM)
        passed = validator(check)
        results[i]["attempts"].append({"strategy": LLM, **check})
        results[i]["valid_repair"] = passed
        if learns:
            reward = reward_fn(check, passed) if reward_fn else (1.0 if passed else 0.0)
            selector.bandit.update(LLM, vector, reward)
            observed.append((vector, _family(tasks[i]), reward))

    return {
        "policy": policy,
        "budget": budget,
        "llm_calls": calls,
        "valid_repairs": sum(r["valid_repair"] for r in results),
        "total_tasks": len(tasks),
        "results": results,
    }
