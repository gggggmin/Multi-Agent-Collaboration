"""Shared adaptive exploration policy for Flask and real-browser environments."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import sqrt
import random
import time
import numpy as np


@dataclass(frozen=True)
class Method:
    selector: str = 'ucb'
    adaptive: bool = False
    interaction: bool = False
    window: int = 0


METHODS = {
    'bfs': Method('bfs'),
    'count': Method('count'),
    'z3': Method(),
    'no_adaptive': Method(interaction=True, window=512),
    'no_interaction': Method(adaptive=True, window=512),
    'no_window': Method(adaptive=True, interaction=True),
    'full': Method(adaptive=True, interaction=True, window=512),
    'action_only': Method('action_only', adaptive=True, window=512),
    'count_adaptive': Method('count', adaptive=True),
}


class LinearSelector:
    def __init__(self, state_size, action_features, method, alpha=1.2):
        self.action_features = np.asarray(action_features, dtype=float)
        self.method = method
        self.alpha = alpha
        self.ncat = self.action_features.shape[1] - 1
        dim = self.action_features.shape[1]
        if method.selector != 'action_only':
            dim += state_size
            if method.interaction:
                dim += state_size * self.ncat
        self.inverse = np.eye(dim)
        self.target = np.zeros(dim)
        self.history = deque()

    def features(self, state, indices):
        a = self.action_features[indices]
        if self.method.selector == 'action_only':
            return a
        s = np.asarray(state, dtype=float)
        rows = np.broadcast_to(s, (len(indices), len(s)))
        components = [rows, a]
        if self.method.interaction:
            components.append((rows[:, :, None] * a[:, None, :self.ncat]).reshape(len(indices), -1))
        return np.concatenate(components, axis=1)

    def choose(self, state, legal, rng):
        x = self.features(state, legal)
        means = x @ (self.inverse @ self.target)
        uncertainty = np.sqrt(np.maximum(np.sum((x @ self.inverse) * x, axis=1), 0))
        scores = means + self.alpha * uncertainty + np.array([rng.random() * 1e-4 for _ in legal])
        return legal[int(np.argmax(scores))]

    def update(self, state, action, reward):
        x = self.features(state, [action])[0]
        # Exact sliding-window ridge: remove the oldest observation before adding the new one.
        if self.method.window and len(self.history) == self.method.window:
            old, old_reward = self.history.popleft()
            ax = self.inverse @ old
            denom = 1.0 - old @ ax
            if denom <= 1e-8:
                a = np.eye(len(x))
                for row, _ in self.history:
                    a += np.outer(row, row)
                self.inverse = np.linalg.inv(a)
            else:
                self.inverse += np.outer(ax, ax) / denom
            self.target -= old_reward * old
        ax = self.inverse @ x
        self.inverse -= np.outer(ax, ax) / (1 + x @ ax)
        self.target += reward * x
        if self.method.window:
            self.history.append((x, reward))


def explore(env, method_name, seed, budget, episode_steps=25):
    method = METHODS[method_name]
    rng = random.Random(seed)
    clock = time.perf_counter()
    states, pages, sa, transitions = Counter(), Counter(), Counter(), Counter()
    legal_map, archive = {}, {}
    edges = defaultdict(lambda: defaultdict(Counter))
    return_attempts = Counter()
    return_successes = Counter()
    found = {}
    area = 0
    return_steps = resets = failed_returns = attempted_returns = 0
    curves = {}
    action_counts = Counter()
    plan = deque()
    target = None

    def observe(snapshot):
        st = env.state(snapshot)
        legal = env.legal(snapshot)
        states[st] += 1
        pages[st[0]] += 1
        legal_map.setdefault(st, set()).update(legal)
        return st, legal

    def unseen(st):
        return [a for a in sorted(legal_map[st]) if not sa[(st, a)]]

    def shortest(st):
        queue = deque([(st, [])])
        visited = {st}
        while queue:
            node, path = queue.popleft()
            if unseen(node):
                return node, path
            if len(path) == 12:
                continue
            for action, outcomes in edges[node].items():
                nxt = outcomes.most_common(1)[0][0]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [action]))
        return None, []

    def choose_return(start, step):
        nonlocal attempted_returns
        candidates = [u for u, p in archive.items() if 0 < len(p) <= 12 and unseen(u)]
        if not candidates:
            candidates = [u for u, p in archive.items() if 0 < len(p) <= 12]
        if not candidates:
            return None, deque()
        grouped = defaultdict(list)
        for u in candidates:
            grouped[u[0]].append(u)
        routes = list(grouped)
        route = rng.choices(routes, [1 / sqrt(pages[p] + 1) for p in routes])[0]
        cells = grouped[route]
        weights = [(len(unseen(u)) + .5) * (1 + .35 * len(archive[u])) / sqrt(states[u] + 1) for u in cells]
        dest = rng.choices(cells, weights)[0]
        probability = .75
        if method.adaptive:
            # Compare estimated opportunity per remaining interaction from reset vs replay.
            # Laplace smoothing handles cold start and unsuccessful replay attempts.
            available = max(0, episode_steps - len(archive[dest])) / episode_steps
            reliability = (return_successes[dest] + 1) / (return_attempts[dest] + 2)
            remote = (len(unseen(dest)) + 1) / (len(legal_map[dest]) + 2) * available * reliability
            local = (len(unseen(start)) + 1) / (len(legal_map[start]) + 2)
            probability *= min(step / 200, 1) * remote / (local + remote)
        if rng.random() >= probability:
            return None, deque()
        attempted_returns += 1
        return_attempts[dest] += 1
        return dest, deque(archive[dest])

    env.start()
    try:
        snapshot = env.reset()
        resets += 1
        st, legal = observe(snapshot)
        archive[st] = []
        path = []
        selector = None if method.selector in ('bfs', 'count') else LinearSelector(len(env.features(snapshot)), env.action_features, method)
        for step in range(1, budget + 1):
            replay = False
            effective = [a for a in legal if not sa[(st, a)]] or legal
            if method.selector == 'bfs':
                if not plan:
                    node, route = shortest(st)
                    if node is not None:
                        plan.extend((a, True) for a in route)
                        plan.append((rng.choice(unseen(node)), False))
                if plan and plan[0][0] in legal:
                    action, replay = plan.popleft()
                else:
                    plan.clear()
                    action = rng.choice(effective)
            else:
                if plan and plan[0] in legal:
                    action = plan.popleft()
                    replay = True
                else:
                    if target is not None:
                        failed_returns += 1
                        target = None
                    plan.clear()
                    if selector is not None:
                        action = selector.choose(env.features(snapshot), effective, rng)
                    else:
                        def count_score(a):
                            n = sa[(st, a)]
                            if not n:
                                return (10., rng.random())
                            nxt = edges[st][a].most_common(1)[0][0]
                            return (1 / sqrt(states[nxt] + 1) + .5 / sqrt(n + 1), rng.random())
                        action = max(effective, key=count_score)
            return_steps += replay
            action_counts[action] += 1
            nxt_snap, terminal, bugs, new_lines = env.step(snapshot, action)
            nxt, nxt_legal = observe(nxt_snap)
            tr = (st, action, nxt)
            new_transition = not transitions[tr]
            transitions[tr] += 1
            sa[(st, action)] += 1
            edges[st][action][nxt] += 1
            path.append(action)
            if nxt not in archive or len(path) < len(archive[nxt]):
                archive[nxt] = list(path)
            if replay and target is not None and not plan:
                if nxt == target:
                    return_successes[target] += 1
                else:
                    failed_returns += 1
                target = None
            for bug in bugs:
                found.setdefault(bug, step)
            area += len(found)
            if selector is not None and not replay:
                reward = 1.5 / sqrt(states[nxt]) + .8 / sqrt(transitions[tr]) + 1 / sqrt(pages[nxt[0]]) + .5 * min(new_lines, 5)
                if nxt == st and not new_transition:
                    reward -= .3
                selector.update(env.features(snapshot), action, reward)
            if step in {budget // 10, budget // 5, budget // 2, budget}:
                curves[str(step)] = dict(bugs=len(found), states=len(states), lines=env.lines())
            if terminal or len(path) >= episode_steps:
                if target is not None:
                    failed_returns += 1
                    target = None
                plan.clear()
                if step < budget:
                    snapshot = env.reset()
                    resets += 1
                    st, legal = observe(snapshot)
                    archive.setdefault(st, [])
                    path = []
                    if method.selector != 'bfs':
                        target, plan = choose_return(st, step)
            else:
                snapshot, st, legal = nxt_snap, nxt, nxt_legal
        return dict(method=method_name, seed=seed, bugs=len(found), bug_auc=area / budget,
                    lines=env.lines(), states=len(states), transitions=len(transitions),
                    return_steps=return_steps, return_attempts=attempted_returns,
                    failed_returns=failed_returns, resets=resets, budget=budget,
                    wall_sec=time.perf_counter()-clock, bugs_found=found, curves=curves,
                    action_counts=dict(action_counts))
    finally:
        env.close()
