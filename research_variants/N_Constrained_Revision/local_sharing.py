"""Task-local reliability weighting from sequential prediction errors."""
import math
import random
from collections import Counter
from statistics import mean

import numpy as np

from shared import HERE, M, digest, read, save
import score_m
from score_m import ARMS, BUDGETS, HealingStrategySelector, IntentVOIBandit, affinities, metrics, replay, task

# The archival loader uses this constant to distinguish 60 main from 36 stress cases.
score_m.HERE = M

LOCAL = "local"
ALL_ARMS = (*ARMS, LOCAL)

def setup(folder=M):
    return score_m.setup(folder)

class LocalSharing(IntentVOIBandit):
    """Prefer similarity feedback when it has helped neighbors before selection."""

    def __init__(self, tasks, vectors, seed, similarities):
        super().__init__(tasks, vectors, seed, variant="no_family", voi_gamma=0)
        self.similarities = similarities
        self.delta = np.zeros((len(tasks), 2))
        self.seen = np.zeros((len(tasks), 2), dtype=bool)
        self.predictions = {}
        self.current_weights = np.full((len(tasks), 2), 0.5)

    def reliability(self, axis):
        known = self.seen[:, axis]
        nearby = self.similarities[:, known]
        # Unit diagonal-free neighborhood weights. Shrink weak evidence toward
        # the fixed 0.5 prior. Positive scores favor the neighbor estimate.
        mass = nearby.sum(axis=1)
        evidence = nearby @ self.delta[known, axis] / np.sqrt(1 + mass)
        return 1 / (1 + np.exp(-np.clip(12 * evidence, -20, 20)))

    def _score_head(self, features, axis):
        base, count, var = super()._score_head(features, axis)
        if not self.idx:
            return base, count, var
        labels = np.asarray(self.feedback)[:, axis]
        observed = np.asarray(self.idx)[labels >= 0]
        weight = self.similarities[:, observed]
        mass = weight.sum(axis=1)
        nearby = (count * base + 2 * (weight @ labels[labels >= 0])) / (count + 2 * mass)
        reliability = self.reliability(axis)
        self.current_weights[:, axis] = reliability
        self.predictions[axis] = (base, nearby, mass > 0)
        return (1 - reliability) * base + reliability * nearby, count + 2 * reliability * mass, var

    def observe_pair(self, i, passed, valid):
        for axis, label in enumerate((passed, valid if passed else None)):
            if label is None or axis not in self.predictions:
                continue
            base, nearby, has_evidence = self.predictions[axis]
            if has_evidence[i]:
                self.delta[i, axis] = (base[i] - label)**2 - (nearby[i] - label)**2
                self.seen[i, axis] = True
        super().observe_pair(i, passed, valid)
        self.predictions.clear()

def local_trace(tasks, vectors, similarities, feedback, seed):
    agent = LocalSharing(tasks, vectors, seed, similarities)
    pending = list(range(len(tasks)))
    trace = []
    for _ in range(max(BUDGETS)):
        pick = agent.choose(pending)
        pending.remove(pick)
        key = tasks[pick]["id"]
        trace.append(dict(id=key, weights=agent.current_weights[pick].tolist()))
        agent.observe_pair(pick, *feedback[key])
    return trace

def compare(name, data, seeds=range(50)):
    tasks = [task(d["j"]) for d in data.values()]
    selector = HealingStrategySelector(allow_llm=True)
    vectors = [selector.context(t["diagnosis"], t["source"], 1) for t in tasks]
    similarity = affinities(tasks)
    feedback = {key: (d["r"]["clean"] is True, d["r"]["gate"]) for key, d in data.items()}
    traces = []
    for seed in seeds:
        order = list(range(len(tasks)))
        random.Random(seed).shuffle(order)
        reordered = [tasks[i] for i in order]
        features = [vectors[i] for i in order]
        weights = similarity[np.ix_(order, order)]
        row = {arm: replay(reordered, features, weights, feedback, seed, arm, max(BUDGETS)) for arm in ARMS}
        row[LOCAL] = local_trace(reordered, features, weights, feedback, seed)
        traces.append(row)
    summaries = {}
    for budget in BUDGETS:
        observations = {arm: [metrics(data, t[arm][:budget]) for t in traces] for arm in ALL_ARMS}
        averages = {arm: {key: mean(row[key] for row in values) for key in values[0]}
                    for arm, values in observations.items()}
        deltas = {}
        for arm in ARMS:
            ds = [local["valid"] - other["valid"] for local, other in zip(observations[LOCAL], observations[arm])]
            deltas[arm] = dict(mean=mean(ds), wins=sum(d > 0 for d in ds), ties=ds.count(0), losses=sum(d < 0 for d in ds))
        summaries[budget] = dict(means=averages, local_minus=deltas)
    save(HERE / "scheduling" / (name + ".json"), dict(budgets=summaries, records=traces))
    print(name, summaries[24], flush=True)

def load_structured():
    folder = HERE / "structured_cart"
    old = setup(M / "stress")
    data = {}
    for key, d in old.items():
        job, patch, result = [read(folder / part / (key + ".json")) for part in ("fixtures", "patches", "measured")]
        assert all(job[k] == d["j"][k] for k in d["j"] if k != "inventory")
        assert digest(job) == patch["hash"] and result["request_id"] == patch["request_id"]
        data[key] = dict(j=job, p=patch, r=result)
    assert len({v["p"]["request_id"] for v in data.values()}) == len(data) == 36
    return old, data

def calibration_check():
    # Fixed, deterministic diagnostic for localized negative transfer.
    agent = object.__new__(LocalSharing)
    agent.similarities = np.array([[0, 0, 0.9, 0.0], [0, 0, 0.0, 0.9],
                                   [0.9, 0, 0, 0], [0, 0.9, 0, 0]])
    agent.seen = np.array([[False, False], [False, False], [True, False], [True, False]])
    agent.delta = np.array([[0., 0.], [0., 0.], [.4, 0.], [-.4, 0.]])
    supported, harmed = agent.reliability(0)[:2]
    assert 0 < harmed < .5 < supported < 1
    assert list(agent.reliability(1)) == [.5] * 4
    return dict(positive=float(supported), negative=float(harmed), unobserved=.5)

if __name__ == "__main__":
    import sys
    if "archive" in sys.argv:
        main = setup()
        stress = setup(M / "stress")
        save(HERE / "reliability_check.json", calibration_check())
        compare("M_main", main)
        compare("M_flat_cart", stress)
        compare("M_mixed", {**main, **stress})
    else:
        old, structured = load_structured()
        compare("N_structured_cart", structured)
        compare("N_mixed", {**setup(), **structured})
        pairs = Counter((v["r"]["independent"], structured[key]["r"]["independent"])
                        for key, v in old.items())
        save(HERE / "cart_pairs.json", [
            dict(flat=a, structured=b, count=n) for (a, b), n in sorted(pairs.items())
        ])
