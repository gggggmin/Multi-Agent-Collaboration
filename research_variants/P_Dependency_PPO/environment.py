"""Controlled simulator for scheduling dependent, fallible test-case amendments."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import gymnasium as gym
import numpy as np
from gymnasium import spaces

EVIDENCE, CONSISTENCY, COVERAGE = range(3)
ACTIONS = (EVIDENCE, CONSISTENCY, COVERAGE)
NAMES = ("evidence", "consistency", "coverage")
COSTS = (.25, 1.0, 1.3)
CAPACITY = 2

@dataclass(frozen=True)
class Trial:
    counts: tuple[int, int, int, int]
    rates: tuple[float, float, float]
    max_rounds: int
    seed: int

def trials(split, n):
    bases = {"train": 8107, "regular": 9109, "shift": 11027, "short": 13109}
    rng = np.random.default_rng(bases[split])
    sizes = (4, 7) if split != "shift" else (5, 8)
    result = []
    for _ in range(n):
        total = int(rng.integers(*sizes))
        mix = [.2, .2, .35, .25] if split != "shift" else [.1, .5, .2, .2]
        state = tuple(int(x) for x in rng.multinomial(total, mix))
        if split == "shift":
            levels = (.55, .72, .91)
        else:
            levels = (.67, .82, .96)
        rates = tuple(float(x) for x in rng.choice(levels, 3))
        rounds = 3 if split == "short" else int(rng.integers(4, 7))
        result.append(Trial(state, rates, rounds, int(rng.integers(1, 2**32))))
    return result

def ready(counts):
    citations, linked, content, coverage = counts
    return (citations + linked > 0, content > 0, coverage > 0)

def project(counts, action):
    available = ready(counts)
    if available[action]:
        return action
    return next(i for i in ACTIONS if available[i])

def batch(counts, action):
    citations, linked, content, coverage = counts
    if action == EVIDENCE:
        first = min(CAPACITY, linked)
        return first, min(CAPACITY-first, citations)
    return (min(CAPACITY, content if action == CONSISTENCY else coverage), 0)

def after(counts, action, a, b):
    citations, linked, content, coverage = counts
    if action == EVIDENCE:
        return citations-b, linked-a, content+a, coverage
    if action == CONSISTENCY:
        return citations, linked, content-a, coverage
    return citations, linked, content, coverage-a

def issues(counts):
    citations, linked, content, coverage = counts
    return citations + 2*linked + content + coverage

def reward(old, new, action):
    return (8.0 if not any(new) else 0.0) + .25*(issues(old)-issues(new)) - .06*COSTS[action]

def observation(counts, rates, remaining, detailed):
    citations, linked, content, coverage = counts
    if detailed:
        values = [citations/8, linked/8, content/8, coverage/8, (content+linked)/8,
                  min(linked, CAPACITY)/CAPACITY]
    else:
        values = [(citations+linked)/8, (content+linked)/8, coverage/8]
    return np.asarray([*values, *(float(x) for x in ready(counts)), *rates, remaining/6], dtype=np.float32)

@lru_cache(maxsize=300000)
def transition(counts, rates, action):
    groups = batch(counts, action)
    probability = rates[action]
    def outcomes(n):
        return [(k, comb(n,k) * probability**k * (1-probability)**(n-k)) for k in range(n+1)]
    return tuple((after(counts, action, a, b), pa*pb)
                 for a,pa in outcomes(groups[0]) for b,pb in outcomes(groups[1]))

@lru_cache(maxsize=400000)
def optimal_value(counts, rates, remaining):
    if remaining <= 0 or not any(counts):
        return 0.
    return max(q_value(counts,rates,remaining,a) for a,ok in enumerate(ready(counts)) if ok)

def q_value(counts, rates, remaining, action):
    return sum(p*(reward(counts,c,action) + optimal_value(c,rates,remaining-1))
               for c,p in transition(counts,rates,action))

def search(counts, rates, remaining, lookahead):
    return max([a for a,ok in enumerate(ready(counts)) if ok],
               key=lambda a: q_value(counts,rates,min(lookahead,remaining),a))

class RevisionEnv(gym.Env):
    def __init__(self, pool, detailed=True):
        self.pool, self.detailed = pool, detailed
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(0, 1, shape=(13 if detailed else 10,), dtype=np.float32)

    def _observe(self):
        return observation(self.counts, self.trial.rates, self.remaining, self.detailed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.trial = options["trial"] if options and "trial" in options else self.pool[int(self.np_random.integers(len(self.pool)))]
        self.counts = self.trial.counts
        self.remaining = self.trial.max_rounds
        self.taken = 0
        self.draws = np.random.default_rng(self.trial.seed).random((self.remaining, 3, 2, 2))
        return self._observe(), {}

    def step(self, action):
        selected = project(self.counts, int(action))
        n, m = batch(self.counts, selected)
        draws = self.draws[self.taken, selected]
        prob = self.trial.rates[selected]
        a = int(np.count_nonzero(draws[0,:n] < prob))
        b = int(np.count_nonzero(draws[1,:m] < prob))
        counts = after(self.counts, selected, a, b)
        r = reward(self.counts, counts, selected)
        self.counts = counts
        self.remaining -= 1
        self.taken += 1
        return (self._observe(), r, not any(counts), self.remaining == 0 and any(counts),
                dict(action=selected, projected=selected!=int(action), cost=COSTS[selected]))
