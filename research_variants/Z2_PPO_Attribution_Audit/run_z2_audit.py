"""Z2 Frozen PPO Attribution Audit & Zero-Bug-Label Confirmation (20 independent seeds x 5,000 steps).

Holds archive return, novelty action mask, observation features, and budget 100% identical across
selectors: sel_uniform, sel_count_greedy, sel_frozen_net, sel_ppo_blind (r_bug=0),
plus sel_ppo_bug_reward (r_bug=5) and bfs_graph (standard zero-RL graph baseline).
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
from math import sqrt
import random
from statistics import mean, median
import sys
import time
import numpy as np
import torch

from integrity import HERE, VARIANTS

sys.path.insert(0, str(VARIANTS / "Z_Stateful_Web_Exploration"))
from env import (  # noqa: E402
    N_ACTIONS, LineCoverageTracker, StatefulWebEnv, abstract_state, obs_vector,
)
import run_benchmark as rb  # noqa: E402
from external_oracle import ExternalBusinessOracle  # noqa: E402

SEEDS = tuple(range(1001, 1021))  # 20 brand-new independent seeds (disjoint from Z's 410..419)
TOTAL_STEPS = 5000
MAX_EP_STEPS = 25
CHECKPOINTS = (500, 1000, 2000, 3000, 4000, 5000)
METHODS = (
    "bfs_graph",
    "sel_uniform",
    "sel_count_greedy",
    "sel_frozen_net",
    "sel_ppo_blind",
    "sel_ppo_bug_reward",
)
ALL_BUGS = (
    "BUG_01_DISCOUNT_RETAINED_BELOW_THRESHOLD",
    "BUG_02_NEGATIVE_TOTAL_COUPON_STACK",
    "BUG_03_CANCEL_STOCK_LEAK",
    "BUG_04_VIP_DISCOUNT_LEAKS_AFTER_LOGOUT",
    "BUG_05_EXPRESS_SHIPPING_LOST_ON_COUPON_UPDATE",
    "BUG_06_DOUBLE_REFUND_OVERFLOW",
    "BUG_07_REORDER_BYPASSES_STOCK_LIMIT",
    "BUG_08_CHECKOUT_EMPTY_ADDRESS_EXPRESS_CRASH",
    "BUG_09_CANCEL_ALREADY_REFUNDED_ORDER",
    "BUG_10_GUEST_CART_MERGE_CLOBBERS_QTY",
)


def run_one(method, seed):
    t_start = time.perf_counter()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = StatefulWebEnv(max_steps=MAX_EP_STEPS)
    oracle = ExternalBusinessOracle()
    cov = LineCoverageTracker()
    graph = rb.TransitionGraph()

    found_bugs = {}  # bug_id -> first_step
    bug_area = 0.0   # sum of len(found_bugs) over steps 1..TOTAL_STEPS -> AUC = bug_area / TOTAL_STEPS
    return_steps = 0
    curves = {}
    state_min_depth = {}
    page_visits = Counter()
    best_path_to = {}

    uses_net = method in ("sel_frozen_net", "sel_ppo_blind", "sel_ppo_bug_reward")
    trains_ppo = method in ("sel_ppo_blind", "sel_ppo_bug_reward")
    uses_bug_reward = (method == "sel_ppo_bug_reward")

    if uses_net:
        net = rb.ActorCritic()
    if trains_ppo:
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        rollout_steps = 125
        buf = defaultdict(list)

    cov.start()
    total_step = 0

    def start_episode():
        snap = env.reset()
        oracle.reset()
        s = abstract_state(snap)
        mask = env.legal_mask(snap)
        obs = obs_vector(snap, env.step_count, env.max_steps)
        graph.record_state(s, mask, obs)
        page_visits[s[0]] += 1
        if s not in state_min_depth:
            state_min_depth[s] = 0
            best_path_to[s] = []
        return snap, s, mask, obs

    def pick_return_path():
        cands = [
            u for u, path in best_path_to.items()
            if path and len(path) <= 12 and graph.unvisited_actions(u)
        ]
        if not cands:
            cands = [u for u, path in best_path_to.items() if path and len(path) <= 12]
        if not cands:
            return deque()
        by_page = defaultdict(list)
        for u in cands:
            by_page[u[0]].append(u)
        pages = list(by_page.keys())
        page_w = [1.0 / sqrt(page_visits[p] + 1.0) for p in pages]
        chosen_page = rng.choices(pages, weights=page_w, k=1)[0]
        page_cands = by_page[chosen_page]
        ws = [
            ((len(graph.unvisited_actions(u)) + 0.5) / sqrt(graph.state_visits[u] + 1.0))
            * (1.0 + 0.35 * state_min_depth.get(u, 0))
            for u in page_cands
        ]
        chosen = rng.choices(page_cands, weights=ws, k=1)[0]
        return deque(best_path_to[chosen])

    snap, s, mask, obs = start_episode()
    ep_path = []
    plan_queue = deque()

    while total_step < TOTAL_STEPS:
        legal = [i for i, ok in enumerate(mask) if ok]
        in_return = False
        logp_val = 0.0
        v_val = 0.0
        eff_mask = mask

        if method == "bfs_graph":
            if not plan_queue:
                target, path = graph.shortest_path_to(s, lambda u: bool(graph.unvisited_actions(u)))
                if target is not None:
                    for pa in path:
                        plan_queue.append((pa, True))
                    plan_queue.append((rng.choice(graph.unvisited_actions(target)), False))
            if plan_queue and mask[plan_queue[0][0]]:
                a, is_ret_step = plan_queue.popleft()
                in_return = is_ret_step
            else:
                plan_queue.clear()
                a = rng.choice(legal)
        else:
            # Identical Route-Balanced Archive Return + Identical Novelty Action Mask across all 5 controlled arms
            if plan_queue and mask[plan_queue[0]]:
                a = plan_queue.popleft()
                in_return = True
            else:
                plan_queue.clear()
                unv = graph.unvisited_actions(s)
                if unv:
                    eff_mask = np.zeros(N_ACTIONS, dtype=bool)
                    for ui in unv:
                        if mask[ui]:
                            eff_mask[ui] = True
                    if not eff_mask.any():
                        eff_mask = mask
                eff_legal = [i for i, ok in enumerate(eff_mask) if ok]

                if method == "sel_uniform":
                    a = rng.choice(eff_legal)
                elif method == "sel_count_greedy":
                    def score_cnt(i):
                        cnt = graph.sa_visits[(s, i)]
                        if cnt == 0:
                            return (10.0, rng.random())
                        nexts = graph.edges[s].get(i)
                        if nexts:
                            nxt = nexts.most_common(1)[0][0]
                            return (1.0 / sqrt(graph.state_visits[nxt] + 1) + 0.5 / sqrt(cnt + 1), rng.random())
                        return (1.0 / sqrt(cnt + 1), rng.random())
                    a = max(eff_legal, key=score_cnt)
                else:
                    # sel_frozen_net, sel_ppo_blind, sel_ppo_bug_reward
                    with torch.no_grad():
                        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                        m = torch.tensor(eff_mask, dtype=torch.bool).unsqueeze(0)
                        logits, v = net(x, m)
                        dist = torch.distributions.Categorical(logits=logits)
                        a_t = dist.sample()
                        a = int(a_t.item())
                        logp_val = float(dist.log_prob(a_t).item())
                        v_val = float(v.item())

        if in_return:
            return_steps += 1

        prev_lines = len(cov.lines)
        snap_next, done, info = env.step(a)
        total_step += 1
        new_lines = len(cov.lines) - prev_lines
        ep_path.append(a)

        # Decoupled external business invariant check (NEVER reads info["bugs"]!)
        ext_bugs = oracle.check(snap, info["action"], snap_next, info["status"])
        new_bug_count = 0
        for b in ext_bugs:
            if b not in found_bugs:
                found_bugs[b] = total_step
                new_bug_count += 1
        bug_area += len(found_bugs)

        s_next = abstract_state(snap_next)
        mask_next = env.legal_mask(snap_next)
        obs_next = obs_vector(snap_next, env.step_count, env.max_steps)

        is_new_trans = (graph.trans_visits[(s, a, s_next)] == 0)
        graph.record_state(s_next, mask_next, obs_next)
        graph.record_transition(s, a, s_next)
        page_visits[s_next[0]] += 1

        if s_next not in best_path_to or len(ep_path) < len(best_path_to[s_next]):
            best_path_to[s_next] = list(ep_path)
            state_min_depth[s_next] = len(ep_path)

        if trains_ppo and not in_return:
            r_state = 1.5 / sqrt(graph.state_visits[s_next])
            r_trans = 0.8 / sqrt(graph.trans_visits[(s, a, s_next)])
            r_page = 1.0 / sqrt(page_visits[s_next[0]])
            r_cov = 0.5 * min(new_lines, 5)
            r_bug = (5.0 * new_bug_count) if uses_bug_reward else 0.0
            r_noop = -0.3 if (s_next == s and not is_new_trans) else 0.0
            reward = r_state + r_trans + r_page + r_cov + r_bug + r_noop

            buf["obs"].append(obs)
            buf["acts"].append(a)
            buf["masks"].append(eff_mask)
            buf["logp"].append(logp_val)
            buf["vals"].append(v_val)
            buf["rews"].append(reward)
            buf["dones"].append(float(done))
            if len(buf["rews"]) >= rollout_steps:
                with torch.no_grad():
                    last_v = 0.0 if done else float(net(
                        torch.tensor(obs_next, dtype=torch.float32).unsqueeze(0),
                        torch.tensor(mask_next, dtype=torch.bool).unsqueeze(0),
                    )[1].item())
                advs = np.zeros(len(buf["rews"]), dtype=np.float32)
                gae = 0.0
                for t in reversed(range(len(buf["rews"]))):
                    nxt_v = last_v if t == len(buf["rews"]) - 1 else buf["vals"][t + 1]
                    non_term = 1.0 - buf["dones"][t]
                    delta = buf["rews"][t] + 0.95 * nxt_v * non_term - buf["vals"][t]
                    gae = delta + 0.95 * 0.95 * non_term * gae
                    advs[t] = gae
                rets = advs + np.asarray(buf["vals"], dtype=np.float32)
                buf["advs"] = advs.tolist()
                buf["rets"] = rets.tolist()
                rb.ppo_update(net, opt, buf)
                buf = defaultdict(list)

        if total_step in CHECKPOINTS:
            curves[str(total_step)] = dict(
                lines=len(cov.lines),
                states=len(graph.state_visits),
                bugs=len(found_bugs),
            )

        if done:
            snap, s, mask, obs = start_episode()
            ep_path = []
            if method == "bfs_graph":
                plan_queue.clear()
            else:
                plan_queue = pick_return_path() if rng.random() < 0.75 else deque()
        else:
            snap, s, mask, obs = snap_next, s_next, mask_next, obs_next

    cov.stop()
    elapsed = round(time.perf_counter() - t_start, 3)
    return dict(
        method=method,
        seed=seed,
        bugs=len(found_bugs),
        bug_auc=round(bug_area / TOTAL_STEPS, 4),
        lines=len(cov.lines),
        states=len(graph.state_visits),
        return_steps=return_steps,
        return_ratio_pct=round(return_steps / TOTAL_STEPS * 100, 2),
        wall_sec=elapsed,
        curves=curves,
        bugs_found=found_bugs,
    )


def bootstrap_ci(diffs, n_boot=5000, seed=20261217):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return dict(
        mean=round(mean(diffs), 3),
        ci95_low=round(means[int(0.025 * n_boot)], 3),
        ci95_high=round(means[int(0.975 * n_boot)], 3),
        wins=sum(1 for d in diffs if d > 0),
        ties=sum(1 for d in diffs if d == 0),
        losses=sum(1 for d in diffs if d < 0),
    )


def main():
    # Seal script & protocol hashes before running
    sealed = {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in ("protocol.md", "external_oracle.py", "run_z2_audit.py")
    }
    (HERE / "sealed.json").write_text(json.dumps(sealed, indent=2), encoding="utf-8")

    t0 = time.time()
    all_runs = {m: [] for m in METHODS}
    for m in METHODS:
        for seed in SEEDS:
            all_runs[m].append(run_one(m, seed))
        runs = all_runs[m]
        bugs_list = [r["bugs"] for r in runs]
        uniq = len({b for r in runs for b in r["bugs_found"]})
        print(
            f"{m:20s} | bugs={mean(bugs_list):4.2f} [{min(bugs_list)}-{max(bugs_list)}] (union={uniq:2d}/10) | "
            f"AUC={mean(r['bug_auc'] for r in runs):5.3f} | "
            f"lines={mean(r['lines'] for r in runs):5.1f} | "
            f"ret%={mean(r['return_ratio_pct'] for r in runs):5.1f}% | "
            f"time={mean(r['wall_sec'] for r in runs):4.2f}s",
            flush=True,
        )

    # Paired bootstrap CIs for sel_ppo_blind (primary) and sel_ppo_bug_reward vs all controlled arms
    comparisons = {}
    for target in ("sel_ppo_blind", "sel_ppo_bug_reward"):
        for ref in ("bfs_graph", "sel_uniform", "sel_count_greedy", "sel_frozen_net"):
            comparisons[f"{target}_vs_{ref}"] = dict(
                bugs=bootstrap_ci([a["bugs"] - b["bugs"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
                bug_auc=bootstrap_ci([a["bug_auc"] - b["bug_auc"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
                lines=bootstrap_ci([a["lines"] - b["lines"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
            )
    comparisons["sel_ppo_bug_reward_vs_sel_ppo_blind"] = dict(
        bugs=bootstrap_ci([a["bugs"] - b["bugs"] for a, b in zip(all_runs["sel_ppo_bug_reward"], all_runs["sel_ppo_blind"], strict=True)]),
        bug_auc=bootstrap_ci([a["bug_auc"] - b["bug_auc"] for a, b in zip(all_runs["sel_ppo_bug_reward"], all_runs["sel_ppo_blind"], strict=True)]),
    )

    # Per-bug Time-to-First-Bug table (detection rate + median steps among detected runs)
    ttfb = {}
    for m in METHODS:
        ttfb[m] = {}
        for b in ALL_BUGS:
            steps = [r["bugs_found"][b] for r in all_runs[m] if b in r["bugs_found"]]
            ttfb[m][b] = dict(
                detected=len(steps),
                total=len(SEEDS),
                median_step_if_found=int(median(steps)) if steps else None,
            )

    print("\n=== Paired 95% CIs (20 independent seeds @ 5,000 steps) ===")
    for k, v in comparisons.items():
        db, da = v["bugs"], v["bug_auc"]
        print(
            f"  {k:38s} | bugs={db['mean']:+6.3f} [{db['ci95_low']:+6.3f},{db['ci95_high']:+6.3f}] ({db['wins']}/{db['ties']}/{db['losses']}) | "
            f"AUC={da['mean']:+6.3f} [{da['ci95_low']:+6.3f},{da['ci95_high']:+6.3f}] ({da['wins']}/{da['ties']}/{da['losses']})"
        )

    out = dict(
        seeds=list(SEEDS),
        total_steps=TOTAL_STEPS,
        max_ep_steps=MAX_EP_STEPS,
        elapsed_sec=round(time.time() - t0, 1),
        runs=all_runs,
        comparisons=comparisons,
        ttfb=ttfb,
    )
    (HERE / "z2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_sec']}s -> z2_results.json")


if __name__ == "__main__":
    main()
