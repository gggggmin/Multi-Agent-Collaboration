"""Require local evidence before carrying feedback over to a new task."""
from statistics import mean
import random

import numpy as np

from shared import HERE, M, read, save
from local_sharing import LocalSharing, load_structured, setup
from score_m import HealingStrategySelector, affinities, metrics, task

class ConservativeSharing(LocalSharing):
    def reliability(self, axis):
        known = self.seen[:, axis]
        weight = self.similarities[:, known]
        mass = weight.sum(axis=1)
        squares = (weight**2).sum(axis=1)
        effective_count = np.divide(mass**2, squares, out=np.zeros_like(mass), where=squares > 0)
        signed_gain = weight @ self.delta[known, axis]
        allowed = (effective_count >= 2) & (signed_gain > 0)
        return np.where(allowed, super().reliability(axis), 0.0)

def compare(name, data, tasks=None, archived=None):
    if archived is None:
        archived = read(HERE / "scheduling" / (name + ".json"))
    if tasks is None:
        tasks = [task(d["j"]) for d in data.values()]
    selector = HealingStrategySelector(allow_llm=True)
    vectors = [selector.context(t["diagnosis"], t["source"], 1) for t in tasks]
    similarity = affinities(tasks)
    traces = []
    for seed, prior in enumerate(archived["records"]):
        order = list(range(len(tasks)))
        random.Random(seed).shuffle(order)
        agent = ConservativeSharing([tasks[i] for i in order], [vectors[i] for i in order], seed,
                                    similarity[np.ix_(order, order)])
        remaining = list(range(len(tasks)))
        trace = []
        for _ in range(32):
            index = agent.choose(remaining)
            remaining.remove(index)
            key = tasks[order[index]]["id"]
            result = data[key]["r"]
            trace.append(dict(id=key, weights=agent.reliability(0)[index].item()))
            agent.observe_pair(index, result["clean"] is True, result["gate"])
        traces.append(trace)
    results = {}
    for b in (8, 16, 24, 32):
        measured = [metrics(data, tr[:b]) for tr in traces]
        diffs = {}
        for arm in archived["records"][0]:
            delta = [m["valid"] - metrics(data, p[arm][:b])["valid"]
                     for m, p in zip(measured, archived["records"], strict=True)]
            diffs[arm] = dict(mean=mean(delta), wins=sum(v > 0 for v in delta),
                              ties=delta.count(0), losses=sum(v < 0 for v in delta))
        results[b] = dict(mean=mean(m["valid"] for m in measured), vs=diffs)
    save(HERE / "scheduling" / ("conservative_" + name + ".json"), dict(budgets=results, records=traces))
    print(name, results[24], flush=True)

if __name__ == "__main__":
    main = setup()
    _, structured = load_structured()
    for name, data in [("N_structured_cart", structured), ("M_main", main), ("N_mixed", {**main, **structured})]:
        compare(name, data)
