"""Chapter 4 (Innovation 2): Intent-Preserving Residual Neural VOI Bandit.

Unifies:
1. Assertion/intent structural features + standard healing context features.
2. Gated Residual Neural Representation (linear base + smoothly activated L2-
   regularized MLP residual) to prevent small-sample overfitting while capturing
   nonlinear context interactions as observations grow.
3. Dual-Head Conditional Posterior: Execution pass P(green | x) x Conditional
   intent preservation P(valid | green, x), filtering out spurious repairs that
   delete or weaken assertions.
4. Empirical-Bayes Hierarchical Shrinkage across both page-template `family`
   and fault `category`, automatically weighting whichever grouping explains
   observed outcome variance (and shrinking to global prior under negative
   control).
5. Budget-Amortized Value-of-Information (VOI) exploration: quantifies the
   expected multi-step exploitation gain of probing an uncertain group over the
   remaining budget, eliminating wasteful exploration when a near-certain arm
   already exists while actively discovering high-yield families on large batches.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from framework.rl.budgeted_healing import (
    LLM,
    LOCAL_RULES,
    POLICIES,
    repair_batch,
    target_only_valid,
    valid_repair,
)
from framework.rl.contextual_healing_bandit import HealingStrategySelector
from experiments.run_healing_scheduler_study import (
    bootstrap_ci,
    evaluator,
    make_fault_set,
)


def extract_intent_features(task: Dict) -> List[float]:
    """Structural assertion & failure-intent features (observable pre-repair)."""
    code = str(task.get("source", ""))
    tb = str(task.get("diagnosis", {}).get("traceback", ""))
    return [
        min(code.count("assert "), 3) / 3.0,
        float("is_visible(" in code),
        float("input_value(" in code),
        float("exact=True" in code),
        float("wait_for(" in code),
        float("==" in code),
        float("get_by_role(" in code),
        float("strict mode" in tb),
    ]


class IntentVOIBandit:
    """Cost-sensitive Intent-Preserving Residual Neural VOI Bandit."""

    def __init__(
        self,
        tasks: List[Dict],
        vectors: List[np.ndarray],
        seed: int = 0,
        *,
        budget: Optional[int] = None,
        variant: str = "full",
        prior_strength: float = 2.0,
        voi_gamma: float = 0.75,
        residual_warmup: float = 8.0,
        enable_family: bool = True,
    ):
        """
        Variants for Chapter 5 ablations:
          - 'full'        : Dual-head + Residual Neural + Hierarchical EB + VOI
          - 'single_head' : Single binary head (no exec/intent decomposition)
          - 'no_residual' : Linear ridge only (no neural residual features)
          - 'no_family'   : Category-only shrinkage (ignores page family)
          - 'no_voi'      : Pure exploitation (gamma=0, no VOI exploration)
          - 'ucb_only'    : Standard UCB bonus instead of VOI
        """
        self.variant = variant
        self.limit = float(max(1, len(tasks) if budget is None else budget))
        self.spent = 0.0
        self.prior_strength = float(prior_strength)
        self.voi_gamma = 0.0 if variant == "no_voi" else float(voi_gamma)
        self.residual_warmup = float(residual_warmup)

        self.cats = np.asarray([str(t["diagnosis"]["category"]) for t in tasks])
        self.fams = np.asarray(
            [str(t.get("family", t.get("scenario", "__none__"))) for t in tasks]
        )
        self.has_family = (
            enable_family and variant != "no_family" and len(set(self.fams.tolist())) > 1
        )
        self.cost = np.asarray([float(t.get("cost", 1.0)) for t in tasks], dtype=float)
        if not np.isfinite(self.cost).all() or (self.cost <= 0).any():
            raise ValueError("invalid task cost")

        base_mat = np.asarray(vectors, dtype=np.float64)
        intent_mat = np.asarray([extract_intent_features(t) for t in tasks], dtype=np.float64)
        self.base_x = base_mat
        self.full_x = np.column_stack([base_mat, intent_mat])
        self.x_tensor = torch.tensor(self.full_x, dtype=torch.float32)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 6000)
            self.encoder = nn.Sequential(
                nn.Linear(self.full_x.shape[1], 12),
                nn.Tanh(),
                nn.Linear(12, 6),
                nn.Tanh(),
            )
            self.head = nn.Linear(6, 2)
            # Small initialization so residual starts near 0
            for m in self.encoder.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.25)
                    nn.init.zeros_(m.bias)
            nn.init.xavier_uniform_(self.head.weight, gain=0.25)
            nn.init.zeros_(self.head.bias)

        self.opt = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.head.parameters()),
            lr=0.015,
            weight_decay=1e-2,
        )
        self.idx: List[int] = []
        self.feedback: List[List[float]] = []

    def _feature_matrix(self) -> np.ndarray:
        """Gated residual representation: [linear_base, 1, gate * neural_residual]."""
        n = len(self.idx)
        ones = np.ones((len(self.base_x), 1), dtype=np.float64)
        if self.variant == "no_residual" or n < 4:
            return np.column_stack([self.base_x, ones])
        gate = n / (n + self.residual_warmup)
        with torch.no_grad():
            res = self.encoder(self.x_tensor).numpy().astype(np.float64)
        return np.column_stack([self.base_x, ones, gate * res])

    @staticmethod
    def _group_signal_weight(groups: np.ndarray, ix: np.ndarray, y: np.ndarray) -> float:
        """Empirical-Bayes weight in [0.25, 1.5] reflecting between-group signal."""
        if len(y) < 3:
            return 1.0
        obs_g = groups[ix]
        uniq = np.unique(obs_g)
        if len(uniq) < 2:
            return 1.0
        global_mean = float(y.mean())
        between = 0.0
        within = 0.0
        for g in uniq:
            yg = y[obs_g == g]
            ng = len(yg)
            mg = float(yg.mean())
            between += ng * (mg - global_mean) ** 2
            within += float(((yg - mg) ** 2).sum())
        df_b = max(len(uniq) - 1, 1)
        df_w = max(len(y) - len(uniq), 1)
        msb = between / df_b
        msw = within / df_w + 0.05
        f_ratio = msb / msw
        # Map F-ratio smoothly to [0.2, 1.6]
        return float(np.clip(0.2 + 0.7 * f_ratio, 0.2, 1.6))

    def _score_head(self, z: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (posterior_mean, effective_n, ridge_var) for head `axis`."""
        n_tasks = len(z)
        if not self.idx:
            return (
                np.full(n_tasks, 0.5, dtype=np.float64),
                np.full(n_tasks, self.prior_strength, dtype=np.float64),
                np.ones(n_tasks, dtype=np.float64),
            )
        labels = np.asarray(self.feedback, dtype=np.float64)[:, axis]
        known = labels >= 0
        if not np.any(known):
            return (
                np.full(n_tasks, 0.5, dtype=np.float64),
                np.full(n_tasks, self.prior_strength, dtype=np.float64),
                np.ones(n_tasks, dtype=np.float64),
            )

        y = labels[known]
        ix = np.asarray(self.idx, dtype=int)[known]
        x_obs = z[ix]
        d = z.shape[1]
        reg = 1.5 * np.eye(d, dtype=np.float64)
        inv = np.linalg.inv(reg + x_obs.T @ x_obs)
        global_prior = float(np.clip((1.0 + y.sum()) / (2.0 + len(y)), 0.1, 0.9))
        mu = np.clip(global_prior + z @ (inv @ (x_obs.T @ (y - global_prior))), 0.02, 0.98)
        var = np.maximum(0.0, ((z @ inv) * z).sum(axis=1))

        # Hierarchical Empirical-Bayes pooling across family & category
        w_cat = self._group_signal_weight(self.cats, ix, y)
        cat_match = (self.cats[:, None] == self.cats[ix][None, :]).astype(np.float64)
        cat_n = cat_match.sum(axis=1)
        cat_s = cat_match @ y

        if self.has_family:
            w_fam = self._group_signal_weight(self.fams, ix, y)
            fam_match = (self.fams[:, None] == self.fams[ix][None, :]).astype(np.float64)
            fam_n = fam_match.sum(axis=1)
            fam_s = fam_match @ y
        else:
            w_fam = 0.0
            fam_n = np.zeros(n_tasks, dtype=np.float64)
            fam_s = np.zeros(n_tasks, dtype=np.float64)

        k0 = self.prior_strength
        eff_n = k0 + w_fam * fam_n + w_cat * cat_n
        mean = (k0 * mu + w_fam * fam_s + w_cat * cat_s) / eff_n
        return np.clip(mean, 0.01, 0.99), eff_n, var

    def _active_groups(self) -> np.ndarray:
        """Select the dominant grouping (family vs category) for VOI sibling propagation."""
        if not self.has_family:
            return self.cats
        if len(self.idx) < 4:
            return self.fams
        labels = np.asarray(self.feedback, dtype=np.float64)[:, 0]
        known = labels >= 0
        if known.sum() < 4:
            return self.fams
        y = labels[known]
        ix = np.asarray(self.idx, dtype=int)[known]
        wf = self._group_signal_weight(self.fams, ix, y)
        wc = self._group_signal_weight(self.cats, ix, y)
        return self.fams if wf >= wc else self.cats

    def choose(self, pending: List[int]) -> int:
        if not self.idx:
            return min(pending, key=lambda j: self.cost[j])

        z = self._feature_matrix()
        g_mean, g_n, g_var = self._score_head(z, 0)
        if self.variant == "single_head":
            p_mean = g_mean
            p_n = g_n
            p_var = g_var
        else:
            h_mean, h_n, h_var = self._score_head(z, 1)
            p_mean = g_mean * h_mean
            p_n = np.minimum(g_n, h_n)
            p_var = g_var + h_var

        rates = p_mean / self.cost

        if self.variant == "ucb_only":
            rem_frac = max(0.0, 1.0 - self.spent / self.limit)
            bonus = 0.6 * np.sqrt(rem_frac * p_var / np.maximum(p_n, 1.0))
            scores = np.minimum(1.0, p_mean + bonus) / self.cost
            return max(pending, key=lambda i: float(scores[i]))

        if self.voi_gamma <= 0.0:
            return max(pending, key=lambda i: float(rates[i]))

        # Budget-Amortized Value-of-Information (VOI)
        pool = np.asarray(pending, dtype=int)
        active_g = self._active_groups()
        pool_g = active_g[pool]
        scores = rates.copy()
        rem_budget = max(0.0, self.limit - self.spent)

        for label in np.unique(pool_g):
            ix = pool[pool_g == label]
            others = pool[pool_g != label]
            if len(ix) < 2 or len(others) == 0:
                continue
            alt = float(rates[others].max())
            p = p_mean[ix]
            n_eff = p_n[ix]
            cost = self.cost[ix]
            alpha_post = p * n_eff
            # One-step Bayesian update on success vs failure
            r_up = ((alpha_post + 1.0) / (n_eff + 1.0)) / cost
            r_dn = (alpha_post / (n_eff + 1.0)) / cost
            future_best = p * np.maximum(r_up, alt) + (1.0 - p) * np.maximum(r_dn, alt)
            voi = np.maximum(0.0, future_best - np.maximum(rates[ix], alt))
            # Amortize over affordable siblings
            affordable = np.clip(
                np.floor((rem_budget - cost) / cost), 0.0, float(len(ix) - 1)
            )
            scores[ix] += self.voi_gamma * affordable * voi

        return max(pending, key=lambda i: float(scores[i]))

    def observe_pair(self, i: int, passed: bool, valid: bool) -> None:
        if valid and not passed:
            raise ValueError("valid repair cannot have failed execution")
        if i in self.idx:
            raise ValueError("duplicate observation for task")
        self.idx.append(i)
        self.spent += float(self.cost[i])
        if self.variant == "single_head":
            self.feedback.append([float(valid), -1.0])
        else:
            self.feedback.append([float(passed), float(valid) if passed else -1.0])

        if self.variant == "no_residual" or len(self.idx) < 4:
            return

        y = torch.tensor(self.feedback, dtype=torch.float32)
        known = y >= 0
        for _ in range(3):
            emb = self.encoder(self.x_tensor[self.idx])
            logits = self.head(emb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[known], y[known])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()


def dispatch_intent_voi(
    rows: List[Dict],
    budget: int,
    seed: int,
    evaluate_fn,
    *,
    variant: str = "full",
    local: bool = True,
    validator=valid_repair,
    enable_family: bool = True,
) -> Dict:
    """Run local rules then allocate LLM budget with IntentVOIBandit."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    encoder = HealingStrategySelector(allow_llm=True)
    done, rem, observed, vectors, calls = [], [], [], [], []
    spent = 0.0
    true_valid_count = 0

    for i, row in enumerate(rows):
        rule = LOCAL_RULES.get(row["diagnosis"]["category"]) if local else None
        if rule:
            check = evaluate_fn(row, rule)
            if validator(check):
                done.append(i)
                if valid_repair(check):
                    true_valid_count += 1
                continue
        rem.append(i)
        observed.append(
            {k: row[k] for k in ("diagnosis", "source", "cost", "family", "scenario") if k in row}
        )
        vectors.append(encoder.context(row["diagnosis"], row["source"], 1 + bool(rule)))

    if rem:
        ranker = IntentVOIBandit(
            observed, vectors, seed=seed, budget=budget, variant=variant,
            enable_family=enable_family,
        )
        queue = list(range(len(rem)))
        while queue:
            feasible = [j for j in queue if ranker.cost[j] <= budget - spent + 1e-9]
            if not feasible:
                break
            j = ranker.choose(feasible)
            queue.remove(j)
            i = rem[j]
            spent += float(ranker.cost[j])
            check = evaluate_fn(rows[i], LLM)
            believed_ok = validator(check)
            is_true_ok = valid_repair(check)
            green = check.get("target_passed") is True
            ranker.observe_pair(j, green, believed_ok)
            calls.append([i, int(believed_ok), int(is_true_ok)])
            if is_true_ok:
                true_valid_count += 1

    return {
        "believed_repairs": len(done) + sum(c[1] for c in calls),
        "true_valid_repairs": true_valid_count,
        "spurious_accepted": (len(done) + sum(c[1] for c in calls)) - true_valid_count,
        "local_count": len(done),
        "calls": len(calls),
        "spent": spent,
        "trace": calls,
    }


def run_all():
    out_dir = Path(__file__).resolve().parent / "study_inno2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Real Historical Fault Replay: Spree (24) & Flask (24), 50 orders
    # ------------------------------------------------------------------
    replay_summary = {}
    for system, rel_path in (
        ("Spree", "artifacts/experiments/spree_live_repair_20261123/results.json"),
        ("Flask", "artifacts/experiments/budgeted_healing_20261122/results.json"),
    ):
        data = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
        rows = [t for t in data["matrix"] if t["system"] == system]
        for r in rows:
            r.setdefault("family", r.get("scenario"))
        replay_summary[system] = {}
        for budget in (6, 12, 20):
            # Evaluate on both the original 10 seeds (0..9) AND 50 seeds (0..49)
            scores_10: Dict[str, List[int]] = {}
            scores_50: Dict[str, List[int]] = {}
            for seed in range(50):
                order = list(rows)
                random.Random(seed).shuffle(order)
                for pol in ("fifo", "greedy", "budgeted_linucb", "budget_transfer"):
                    cnt = repair_batch(order, evaluator, budget, policy=pol)["valid_repairs"]
                    scores_50.setdefault(pol, []).append(cnt)
                    if seed < 10:
                        scores_10.setdefault(pol, []).append(cnt)
                for v in ("full", "single_head", "no_residual", "no_family", "no_voi", "ucb_only"):
                    cnt = dispatch_intent_voi(order, budget, seed, evaluator, variant=v)[
                        "true_valid_repairs"
                    ]
                    key = f"intent_voi_{v}"
                    scores_50.setdefault(key, []).append(cnt)
                    if seed < 10:
                        scores_10.setdefault(key, []).append(cnt)

            replay_summary[system][str(budget)] = {
                "seeds_10": {k: round(float(np.mean(v)), 3) for k, v in scores_10.items()},
                "seeds_50": {k: round(float(np.mean(v)), 3) for k, v in scores_50.items()},
            }
            s10 = replay_summary[system][str(budget)]["seeds_10"]
            s50 = replay_summary[system][str(budget)]["seeds_50"]
            print(
                f"[Replay {system:5s} B={budget:2d}] 10-seed: fifo={s10['fifo']:.2f}, greedy={s10['greedy']:.2f}, "
                f"linucb={s10['budgeted_linucb']:.2f}, b_trans={s10['budget_transfer']:.2f}, "
                f"OURS={s10['intent_voi_full']:.2f} | 50-seed: greedy={s50['greedy']:.2f}, OURS={s50['intent_voi_full']:.2f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 2. Synthetic Stress & Generalization Benchmark (80 batches x 120 faults)
    # ------------------------------------------------------------------
    stress_summary = {}
    for structured in (True, False):
        label = "family_structured" if structured else "negative_control"
        stress_summary[label] = {}
        for budget in (12, 24, 36):
            per_method: Dict[str, List[int]] = {}
            for seed in range(8400, 8480):  # 80 batches
                tasks = make_fault_set(
                    seed, 120, 12, family_structured=structured, spurious_rate=0.35
                )
                for pol in ("fifo", "greedy", "budgeted_linucb", "budget_transfer"):
                    cnt = repair_batch(tasks, evaluator, budget, policy=pol)["valid_repairs"]
                    per_method.setdefault(pol, []).append(cnt)
                for v in ("full", "single_head", "no_residual", "no_family", "no_voi", "ucb_only"):
                    cnt = dispatch_intent_voi(tasks, budget, seed, evaluator, variant=v)[
                        "true_valid_repairs"
                    ]
                    per_method.setdefault(f"intent_voi_{v}", []).append(cnt)

            means = {k: round(float(np.mean(v)), 3) for k, v in per_method.items()}
            ours = per_method["intent_voi_full"]
            paired = {}
            for cmp_key in ("fifo", "greedy", "budgeted_linucb", "budget_transfer",
                            "intent_voi_single_head", "intent_voi_no_residual",
                            "intent_voi_no_family", "intent_voi_no_voi", "intent_voi_ucb_only"):
                diffs = [a - b for a, b in zip(ours, per_method[cmp_key])]
                lo, hi = bootstrap_ci([float(x) for x in diffs])
                paired[f"vs_{cmp_key}"] = {
                    "mean_diff": round(float(np.mean(diffs)), 3),
                    "ci95": [lo, hi],
                    "wins": sum(d > 0 for d in diffs),
                    "losses": sum(d < 0 for d in diffs),
                }
            stress_summary[label][str(budget)] = {"means": means, "paired": paired}
            print(
                f"[Stress {label:17s} B={budget:2d}] fifo={means['fifo']:.2f}, greedy={means['greedy']:.2f}, "
                f"linucb={means['budgeted_linucb']:.2f}, b_trans={means['budget_transfer']:.2f}, "
                f"OURS={means['intent_voi_full']:.2f} "
                f"(vs greedy {paired['vs_greedy']['mean_diff']:+.2f} {paired['vs_greedy']['ci95']}, "
                f"vs b_trans {paired['vs_budget_transfer']['mean_diff']:+.2f} {paired['vs_budget_transfer']['ci95']})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 3. Spurious-Repair Sensitivity Study (Intent Guard vs Target-Only)
    # ------------------------------------------------------------------
    spurious_study = {}
    for sp_rate in (0.0, 0.35, 0.65):
        rows_trusted, rows_naive = [], []
        for seed in range(9000, 9060):
            tasks = make_fault_set(seed, 120, 12, family_structured=True, spurious_rate=sp_rate)
            r_trust = dispatch_intent_voi(
                tasks, 24, seed, evaluator, variant="full", validator=valid_repair
            )
            r_naive = dispatch_intent_voi(
                tasks, 24, seed, evaluator, variant="full", validator=target_only_valid
            )
            rows_trusted.append(r_trust)
            rows_naive.append(r_naive)
        spurious_study[str(sp_rate)] = {
            "trusted_true_valid": round(float(np.mean([r["true_valid_repairs"] for r in rows_trusted])), 3),
            "trusted_spurious": round(float(np.mean([r["spurious_accepted"] for r in rows_trusted])), 3),
            "naive_believed": round(float(np.mean([r["believed_repairs"] for r in rows_naive])), 3),
            "naive_true_valid": round(float(np.mean([r["true_valid_repairs"] for r in rows_naive])), 3),
            "naive_spurious": round(float(np.mean([r["spurious_accepted"] for r in rows_naive])), 3),
        }
        print(f"[Spurious rate={sp_rate:.2f}] {spurious_study[str(sp_rate)]}", flush=True)

    payload = {
        "replay": replay_summary,
        "stress": stress_summary,
        "spurious_study": spurious_study,
    }
    (out_dir / "innovation2_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved innovation2_results.json", flush=True)


if __name__ == "__main__":
    run_all()
