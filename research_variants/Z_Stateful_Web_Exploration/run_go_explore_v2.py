"""Test Route-Balanced Go-Explore + PBRS-PPO vs Route-Balanced Zero-RL Go-Explore (10 seeds x 5k)."""
from collections import Counter, defaultdict, deque
import json
from math import exp, sqrt
import random
from statistics import mean
import time
import numpy as np
import torch

from env import (
    LineCoverageTracker, StatefulWebEnv, abstract_state, obs_vector,
)
from integrity import HERE
import run_benchmark as rb

SEEDS = tuple(range(410, 420))
TOTAL_STEPS = 5000
MAX_EP_STEPS = 25
CHECKPOINTS = (500, 1000, 2000, 3000, 4000, 5000)


def run_route_balanced_go_explore(use_ppo, seed):
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = StatefulWebEnv(max_steps=MAX_EP_STEPS)
    cov = LineCoverageTracker()
    graph = rb.TransitionGraph()

    found_bugs = {}
    deep_states = set()
    curves = {}
    state_min_depth = {}
    page_visits = Counter()
    best_path_to = {}
    dist_map = {}

    if use_ppo:
        net = rb.ActorCritic()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        rollout_steps = 125
        buf = defaultdict(list)

    cov.start()
    total_step = 0

    def start_episode():
        snap = env.reset()
        s = abstract_state(snap)
        mask = env.legal_mask(snap)
        obs = obs_vector(snap, env.step_count, env.max_steps)
        graph.record_state(s, mask, obs)
        page_visits[s[0]] += 1
        if s not in state_min_depth:
            state_min_depth[s] = 0
            best_path_to[s] = []
        if rb.is_deep_state(s):
            deep_states.add(s)
        return snap, s, mask, obs

    def pick_return_path():
        # Domain-agnostic route-balanced frontier archive selection:
        # 1) Pick a route/page inversely proportional to sqrt(page_visits)
        # 2) Within that route, pick a frontier state weighted by unvisited_actions * depth / sqrt(state_visits)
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
    return_queue = deque()

    while total_step < TOTAL_STEPS:
        legal = [i for i, ok in enumerate(mask) if ok]
        in_return = bool(return_queue and mask[return_queue[0]])
        logp_val = 0.0
        v_val = 0.0

        if in_return:
            a = return_queue.popleft()
        else:
            return_queue.clear()
            if use_ppo:
                with torch.no_grad():
                    x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    m = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
                    logits, v = net(x, m)
                    dist = torch.distributions.Categorical(logits=logits)
                    a_t = dist.sample()
                    a = int(a_t.item())
                    logp_val = float(dist.log_prob(a_t).item())
                    v_val = float(v.item())
            else:
                unv = [i for i in legal if graph.sa_visits[(s, i)] == 0]
                a = rng.choice(unv) if unv else rng.choice(legal)

        prev_lines = len(cov.lines)
        snap_next, done, info = env.step(a)
        total_step += 1
        new_lines = len(cov.lines) - prev_lines
        ep_path.append(a)

        s_next = abstract_state(snap_next)
        mask_next = env.legal_mask(snap_next)
        obs_next = obs_vector(snap_next, env.step_count, env.max_steps)

        is_new_state = (graph.state_visits[s_next] == 0)
        is_new_trans = (graph.trans_visits[(s, a, s_next)] == 0)
        graph.record_state(s_next, mask_next, obs_next)
        graph.record_transition(s, a, s_next)
        page_visits[s_next[0]] += 1
        if rb.is_deep_state(s_next):
            deep_states.add(s_next)

        if s_next not in best_path_to or len(ep_path) < len(best_path_to[s_next]):
            best_path_to[s_next] = list(ep_path)
            state_min_depth[s_next] = len(ep_path)

        new_bug_count = 0
        for b in info["bugs"]:
            if b not in found_bugs:
                found_bugs[b] = total_step
                new_bug_count += 1

        if use_ppo and not in_return:
            r_state = 1.5 / sqrt(graph.state_visits[s_next])
            r_trans = 0.8 / sqrt(graph.trans_visits[(s, a, s_next)])
            r_page = 1.0 / sqrt(page_visits[s_next[0]])
            r_cov = 0.5 * min(new_lines, 5)
            r_bug = 5.0 * new_bug_count
            r_noop = -0.3 if (s_next == s and not is_new_trans) else 0.0
            if is_new_state or is_new_trans or not dist_map:
                dist_map = graph.distances_to_frontiers()
            phi_s = -0.4 * dist_map.get(s, 10)
            phi_sn = -0.4 * dist_map.get(s_next, 10)
            r_pbrs = (0.0 if done else 0.95 * phi_sn) - phi_s
            reward = r_state + r_trans + r_page + r_cov + r_bug + r_noop + r_pbrs

            buf["obs"].append(obs)
            buf["acts"].append(a)
            buf["masks"].append(mask)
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
                deep_states=len(deep_states),
                transitions=len(graph.trans_visits),
                bugs=len(found_bugs),
            )

        if done:
            snap, s, mask, obs = start_episode()
            ep_path = []
            return_queue = pick_return_path() if rng.random() < 0.75 else deque()
        else:
            snap, s, mask, obs = snap_next, s_next, mask_next, obs_next

    cov.stop()
    return dict(
        method="rb_go_explore_ppo" if use_ppo else "rb_go_explore_random",
        seed=seed,
        final=curves[str(TOTAL_STEPS)],
        curves=curves,
        bugs_found=found_bugs,
    )


def bootstrap_ci(diffs, n_boot=5000, seed=20261217):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return dict(
        mean=round(mean(diffs), 2),
        ci95_low=round(means[int(0.025 * n_boot)], 2),
        ci95_high=round(means[int(0.975 * n_boot)], 2),
        wins=sum(1 for d in diffs if d > 0),
        ties=sum(1 for d in diffs if d == 0),
        losses=sum(1 for d in diffs if d < 0),
    )


def main():
    t0 = time.time()
    prior = json.loads((HERE / "gate1_go_explore_10seeds_5k.json").read_text(encoding="utf-8"))
    new_runs = {}
    for name, use_ppo in (("rb_go_explore_random", False), ("rb_go_explore_ppo", True)):
        runs = [run_route_balanced_go_explore(use_ppo, s) for s in SEEDS]
        new_runs[name] = runs
        f = [r["final"] for r in runs]
        b1k = mean(r["curves"]["1000"]["bugs"] for r in runs)
        b2k = mean(r["curves"]["2000"]["bugs"] for r in runs)
        b5k = mean(x["bugs"] for x in f)
        uniq = len({b for r in runs for b in r["bugs_found"]})
        print(
            f"{name:22s} | lines={mean(x['lines'] for x in f):5.1f} | "
            f"deep={mean(x['deep_states'] for x in f):5.1f} | "
            f"bugs@1k={b1k:4.2f} @2k={b2k:4.2f} @5k={b5k:4.2f}/10 | union={uniq:2d}/10",
            flush=True,
        )

    all_runs = prior["runs"] | new_runs
    print("\n=== Paired 95% CIs (rb_go_explore_ppo vs ALL baselines, 10 seeds @ 5,000 steps) ===")
    comps = {}
    for ref in ("random", "dfs", "greedy_curiosity", "bfs_graph", "plain_ppo", "bsg_ppo", "rb_go_explore_random"):
        dl = bootstrap_ci([a["final"]["lines"] - b["final"]["lines"]
                           for a, b in zip(all_runs["rb_go_explore_ppo"], all_runs[ref], strict=True)])
        db = bootstrap_ci([a["final"]["bugs"] - b["final"]["bugs"]
                           for a, b in zip(all_runs["rb_go_explore_ppo"], all_runs[ref], strict=True)])
        comps[f"rb_go_explore_ppo_vs_{ref}"] = dict(lines=dl, bugs=db)
        print(
            f"  vs {ref:22s} | lines={dl['mean']:+6.2f} [{dl['ci95_low']:+6.2f}, {dl['ci95_high']:+6.2f}] (W/T/L={dl['wins']}/{dl['ties']}/{dl['losses']}) | "
            f"bugs={db['mean']:+5.2f} [{db['ci95_low']:+5.2f}, {db['ci95_high']:+5.2f}] (W/T/L={db['wins']}/{db['ties']}/{db['losses']})"
        )

    out = dict(
        seeds=list(SEEDS),
        total_steps=TOTAL_STEPS,
        elapsed_sec=round(time.time() - t0, 1),
        runs=all_runs,
        comparisons=comps,
    )
    (HERE / "gate1_rb_go_explore_10seeds_5k.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_sec']}s -> gate1_rb_go_explore_10seeds_5k.json")


if __name__ == "__main__":
    main()
