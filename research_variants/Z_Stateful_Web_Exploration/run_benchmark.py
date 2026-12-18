"""Gate 1 Benchmark for Z_Stateful_Web_Exploration.

Compares 7 exploration methods over 5 random seeds (2,000 steps each, episode horizon 25) on the
real stateful Flask e-commerce SUT, measuring:
  - Real backend executed line coverage (sys.monitoring)
  - Unique abstract business states & deep business states
  - Unique transitions
  - Real multi-step business bugs triggered (out of 10) at steps 500, 1000, 2000
"""
from collections import Counter, defaultdict, deque
import json
from math import sqrt
import random
from statistics import mean
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import (
    N_ACTIONS, OBS_DIM, LineCoverageTracker, StatefulWebEnv,
    abstract_state, obs_vector,
)
from integrity import HERE

SEEDS = (410, 411, 412, 413, 414)
TOTAL_STEPS = 2000
MAX_EP_STEPS = 25
CHECKPOINTS = (250, 500, 1000, 1500, 2000)


def is_deep_state(s):
    if s == ("error",):
        return True
    page, _role, _n, _lap, _lim, _sub, coupon, ship, _addr, last_ord, _sz = s
    return (page in ("checkout", "orders")) or (coupon != "") or (ship == "express") or (last_ord != "none")


class TransitionGraph:
    """Online directed abstract state transition graph with shortest-path & frontier PBRS."""

    def __init__(self):
        self.edges = defaultdict(dict)          # s -> {a: Counter(s')}
        self.rev_adj = defaultdict(set)         # s' -> set(s)
        self.state_visits = Counter()
        self.sa_visits = Counter()
        self.trans_visits = Counter()
        self.legal_actions = {}                 # s -> list[int]
        self.state_obs = {}                     # s -> representative obs_vector

    def record_state(self, s, mask, obs_vec):
        self.state_visits[s] += 1
        if s not in self.legal_actions:
            self.legal_actions[s] = [i for i, ok in enumerate(mask) if ok]
        if s not in self.state_obs:
            self.state_obs[s] = obs_vec

    def record_transition(self, s, a, s_next):
        self.sa_visits[(s, a)] += 1
        self.trans_visits[(s, a, s_next)] += 1
        if a not in self.edges[s]:
            self.edges[s][a] = Counter()
        self.edges[s][a][s_next] += 1
        self.rev_adj[s_next].add(s)

    def unvisited_actions(self, s):
        return [a for a in self.legal_actions.get(s, ()) if self.sa_visits[(s, a)] == 0]

    def frontier_states(self):
        return [s for s in self.state_visits if self.unvisited_actions(s)]

    def distances_to_frontiers(self, frontiers=None):
        """Reverse BFS from frontier set -> dict[s: min_dist]."""
        if frontiers is None:
            frontiers = self.frontier_states()
        dist = {}
        q = deque()
        for f in frontiers:
            dist[f] = 0
            q.append(f)
        while q:
            u = q.popleft()
            d = dist[u]
            for prev in self.rev_adj.get(u, ()):
                if prev not in dist:
                    dist[prev] = d + 1
                    q.append(prev)
        return dist

    def shortest_path_to(self, start, target_pred):
        """BFS from start returning (target_state, [actions]) where target_pred(u) is True."""
        if target_pred(start):
            return start, []
        q = deque([(start, [])])
        visited = {start}
        while q:
            u, path = q.popleft()
            if len(path) >= 12:
                continue
            for a, next_counts in self.edges.get(u, {}).items():
                # Most frequent transition target
                v = next_counts.most_common(1)[0][0]
                if v in visited:
                    continue
                new_path = path + [a]
                if target_pred(v):
                    return v, new_path
                visited.add(v)
                q.append((v, new_path))
        return None, []


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, mask=None):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


def ppo_update(net, opt, batch, clip_eps=0.2, vf_coef=0.5, ent_coef=0.03, epochs=4):
    obs = torch.tensor(np.asarray(batch["obs"]), dtype=torch.float32)
    acts = torch.tensor(batch["acts"], dtype=torch.long)
    masks = torch.tensor(np.asarray(batch["masks"]), dtype=torch.bool)
    old_lp = torch.tensor(batch["logp"], dtype=torch.float32)
    rets = torch.tensor(batch["rets"], dtype=torch.float32)
    advs = torch.tensor(batch["advs"], dtype=torch.float32)
    if len(advs) > 1:
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

    for _ in range(epochs):
        logits, vals = net(obs, masks)
        dist = torch.distributions.Categorical(logits=logits)
        lp = dist.log_prob(acts)
        ratio = torch.exp(lp - old_lp)
        surr1 = ratio * advs
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advs
        pi_loss = -torch.min(surr1, surr2).mean()
        v_loss = F.mse_loss(vals, rets)
        ent = dist.entropy().mean()
        loss = pi_loss + vf_coef * v_loss - ent_coef * ent
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()


class QValueNet(nn.Module):
    """Lightweight neural state-action value predictor for BSG Value-Guided Frontier Planner."""
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


def run_episode_series(method, seed):
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = StatefulWebEnv(max_steps=MAX_EP_STEPS)
    cov = LineCoverageTracker()
    graph = TransitionGraph()

    found_bugs = {}          # bug -> first_step
    deep_states = set()
    curves = {}

    # RL / Value components
    is_ppo = method in ("plain_ppo", "bsg_ppo")
    is_val_graph = (method == "bsg_value_graph")
    if is_ppo:
        net = ActorCritic()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        rollout_steps = 125
        buf = defaultdict(list)
    if is_val_graph:
        qnet = QValueNet()
        qopt = torch.optim.Adam(qnet.parameters(), lr=5e-3)
        replay = deque(maxlen=1000)

    cov.start()
    total_step = 0
    snap = env.reset()
    s = abstract_state(snap)
    mask = env.legal_mask(snap)
    obs = obs_vector(snap, env.step_count, env.max_steps)
    graph.record_state(s, mask, obs)
    if is_deep_state(s):
        deep_states.add(s)

    plan_queue = deque()
    dist_map = {}

    while total_step < TOTAL_STEPS:
        legal = [i for i, ok in enumerate(mask) if ok]

        # --- Choose Action ---
        logp_val = 0.0
        v_val = 0.0
        if method == "random":
            a = rng.choice(legal)
        elif method == "dfs":
            unv = [i for i in legal if graph.sa_visits[(s, i)] == 0]
            if unv:
                a = rng.choice(unv)
            else:
                min_v = min(graph.sa_visits[(s, i)] for i in legal)
                cands = [i for i in legal if graph.sa_visits[(s, i)] == min_v]
                a = rng.choice(cands)
        elif method == "greedy_curiosity":
            def score_greedy(i):
                cnt = graph.sa_visits[(s, i)]
                if cnt == 0:
                    return (10.0, rng.random())
                # Prefer transition leading to lowest-visit state
                nexts = graph.edges[s].get(i)
                if nexts:
                    nxt = nexts.most_common(1)[0][0]
                    return (1.0 / sqrt(graph.state_visits[nxt] + 1) + 0.5 / sqrt(cnt + 1), rng.random())
                return (1.0 / sqrt(cnt + 1), rng.random())
            a = max(legal, key=score_greedy)
        elif method == "bfs_graph":
            if not plan_queue:
                target, path = graph.shortest_path_to(s, lambda u: bool(graph.unvisited_actions(u)))
                if target is not None:
                    for pa in path:
                        plan_queue.append(pa)
                    plan_queue.append(rng.choice(graph.unvisited_actions(target)))
            a = plan_queue.popleft() if (plan_queue and mask[plan_queue[0]]) else rng.choice(legal)
            if not mask[a]:
                plan_queue.clear()
                a = rng.choice(legal)
        elif is_val_graph:
            # Online State-Graph + Learned Neural Value-Prioritized Frontier Selection
            if not plan_queue:
                frontiers = graph.frontier_states()
                if frontiers:
                    # Score every frontier (u, unvisited_a) by learned Q(u, a) - step_cost * dist(s, u)
                    # Compute BFS distances from current s
                    dists = {s: 0}
                    paths = {s: []}
                    q = deque([s])
                    while q:
                        u = q.popleft()
                        if len(paths[u]) >= 10:
                            continue
                        for act, ncnt in graph.edges.get(u, {}).items():
                            v = ncnt.most_common(1)[0][0]
                            if v not in dists:
                                dists[v] = dists[u] + 1
                                paths[v] = paths[u] + [act]
                                q.append(v)
                    reachable_f = [u for u in frontiers if u in dists]
                    if reachable_f:
                        f_obs = torch.tensor(np.asarray([graph.state_obs[u] for u in reachable_f]), dtype=torch.float32)
                        with torch.no_grad():
                            q_vals = qnet(f_obs).numpy()
                        best_pair = None
                        best_score = -1e9
                        for ui, u in enumerate(reachable_f):
                            d = dists[u]
                            for ua in graph.unvisited_actions(u):
                                # Value-guided frontier score: learned expected downstream novelty/bug - mild distance penalty
                                sc = float(q_vals[ui, ua]) - 0.12 * d + rng.uniform(0, 0.05)
                                if sc > best_score:
                                    best_score = sc
                                    best_pair = (u, ua)
                        if best_pair is not None:
                            u_best, ua_best = best_pair
                            for pa in paths[u_best]:
                                plan_queue.append(pa)
                            plan_queue.append(ua_best)
            if plan_queue and mask[plan_queue[0]]:
                a = plan_queue.popleft()
            else:
                plan_queue.clear()
                a = rng.choice(legal)
        elif is_ppo:
            with torch.no_grad():
                x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                m = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
                logits, v = net(x, m)
                dist = torch.distributions.Categorical(logits=logits)
                a_t = dist.sample()
                a = int(a_t.item())
                logp_val = float(dist.log_prob(a_t).item())
                v_val = float(v.item())

        # --- Step Real Flask SUT ---
        prev_lines = len(cov.lines)
        snap_next, done, info = env.step(a)
        total_step += 1
        new_lines = len(cov.lines) - prev_lines

        s_next = abstract_state(snap_next)
        mask_next = env.legal_mask(snap_next)
        obs_next = obs_vector(snap_next, env.step_count, env.max_steps)

        is_new_state = (graph.state_visits[s_next] == 0)
        is_new_trans = (graph.trans_visits[(s, a, s_next)] == 0)
        graph.record_state(s_next, mask_next, obs_next)
        graph.record_transition(s, a, s_next)
        if is_deep_state(s_next):
            deep_states.add(s_next)

        new_bug_count = 0
        for b in info["bugs"]:
            if b not in found_bugs:
                found_bugs[b] = total_step
                new_bug_count += 1

        # Compute intrinsic + coverage + bug reward
        r_state = 1.5 / sqrt(graph.state_visits[s_next])
        r_trans = 0.8 / sqrt(graph.trans_visits[(s, a, s_next)])
        r_cov = 0.5 * min(new_lines, 5)
        r_bug = 5.0 * new_bug_count
        r_noop = -0.3 if (s_next == s and not is_new_trans) else 0.0
        reward = r_state + r_trans + r_cov + r_bug + r_noop

        if method == "bsg_ppo":
            # Potential-Based Reward Shaping (PBRS) toward unvisited frontiers on online state graph
            if is_new_state or is_new_trans or not dist_map:
                dist_map = graph.distances_to_frontiers()
            phi_s = -0.4 * dist_map.get(s, 10)
            phi_sn = -0.4 * dist_map.get(s_next, 10)
            reward += (0.0 if done else 0.95 * phi_sn) - phi_s

        if is_val_graph:
            replay.append((obs, a, reward, obs_next, mask_next, float(done)))
            if len(replay) >= 32 and total_step % 8 == 0:
                batch_idx = rng.sample(range(len(replay)), 32)
                b_obs = torch.tensor(np.asarray([replay[i][0] for i in batch_idx]), dtype=torch.float32)
                b_act = torch.tensor([replay[i][1] for i in batch_idx], dtype=torch.long)
                b_rew = torch.tensor([replay[i][2] for i in batch_idx], dtype=torch.float32)
                b_nxt = torch.tensor(np.asarray([replay[i][3] for i in batch_idx]), dtype=torch.float32)
                b_msk = torch.tensor(np.asarray([replay[i][4] for i in batch_idx]), dtype=torch.bool)
                b_don = torch.tensor([replay[i][5] for i in batch_idx], dtype=torch.float32)
                q_pred = qnet(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_nxt = qnet(b_nxt).masked_fill(~b_msk, -1e9).max(dim=1).values
                    target = b_rew + 0.90 * (1.0 - b_don) * q_nxt
                loss = F.smooth_l1_loss(q_pred, target)
                qopt.zero_grad()
                loss.backward()
                qopt.step()

        if is_ppo:
            buf["obs"].append(obs)
            buf["acts"].append(a)
            buf["masks"].append(mask)
            buf["logp"].append(logp_val)
            buf["vals"].append(v_val)
            buf["rews"].append(reward)
            buf["dones"].append(float(done))
            if len(buf["rews"]) >= rollout_steps:
                # GAE(lambda=0.95, gamma=0.95)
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
                ppo_update(net, opt, buf)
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
            snap = env.reset()
            s = abstract_state(snap)
            mask = env.legal_mask(snap)
            obs = obs_vector(snap, env.step_count, env.max_steps)
            graph.record_state(s, mask, obs)
            plan_queue.clear()
        else:
            snap, s, mask, obs = snap_next, s_next, mask_next, obs_next

    cov.stop()
    return dict(
        method=method,
        seed=seed,
        final=curves[str(TOTAL_STEPS)],
        curves=curves,
        bugs_found=found_bugs,
    )


def main():
    t0 = time.time()
    methods = ("random", "dfs", "greedy_curiosity", "bfs_graph", "plain_ppo", "bsg_ppo", "bsg_value_graph")
    all_runs = {m: [] for m in methods}
    for m in methods:
        for seed in SEEDS:
            res = run_episode_series(m, seed)
            all_runs[m].append(res)
        f = [r["final"] for r in all_runs[m]]
        b500 = mean(r["curves"]["500"]["bugs"] for r in all_runs[m])
        b1000 = mean(r["curves"]["1000"]["bugs"] for r in all_runs[m])
        print(
            f"{m:18s} | lines={mean(x['lines'] for x in f):5.1f} | "
            f"states={mean(x['states'] for x in f):5.1f} | deep={mean(x['deep_states'] for x in f):5.1f} | "
            f"trans={mean(x['transitions'] for x in f):6.1f} | "
            f"bugs@500={b500:4.2f} @1k={b1000:4.2f} @2k={mean(x['bugs'] for x in f):4.2f}/10",
            flush=True,
        )

    out = dict(
        seeds=list(SEEDS),
        total_steps=TOTAL_STEPS,
        max_ep_steps=MAX_EP_STEPS,
        elapsed_sec=round(time.time() - t0, 1),
        runs=all_runs,
    )
    (HERE / "gate1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_sec']}s -> gate1_results.json")


if __name__ == "__main__":
    main()
