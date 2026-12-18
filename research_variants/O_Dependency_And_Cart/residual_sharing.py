"""Online similarity borrowing on prediction residuals with per-head validation."""
import random
from statistics import mean

import numpy as np

from paths_o import HERE, M, N, digest, read, save
from local_sharing import IntentVOIBandit, HealingStrategySelector, affinities, load_structured, metrics, setup, task

class ResidualSharing(IntentVOIBandit):
    def __init__(self, tasks, vectors, seed, similarity):
        super().__init__(tasks, vectors, seed, variant="no_family", voi_gamma=0)
        self.similarity = similarity
        self.observed = np.zeros((len(tasks), 2), dtype=bool)
        self.evaluated = np.zeros_like(self.observed)
        self.residual = np.zeros((len(tasks), 2))
        self.gain = np.zeros_like(self.residual)
        self.predictions = {}
        self.applied = np.zeros_like(self.residual)

    def _score_head(self, features, axis):
        base, count, variance = super()._score_head(features, axis)
        old = self.observed[:, axis]
        neighbors = self.similarity[:, old]
        mass = neighbors.sum(axis=1)
        correction = neighbors @ self.residual[old, axis] / (2 + mass)
        local = np.clip(base + correction, .01, .99)
        tested = self.evaluated[:, axis]
        evaluators = self.similarity[:, tested]
        gain_mass = evaluators.sum(axis=1)
        benefit = evaluators @ self.gain[tested, axis]
        # Only a demonstrated gain permits the residual correction. Shrink
        # weak corroboration continuously instead of forcing a 0.5 starting mix.
        strength = gain_mass / (2 + gain_mass)
        active = (benefit > 0) * strength
        self.predictions[axis] = (base, local, mass > 0)
        self.applied[:, axis] = active
        return base + active * (local - base), count, variance

    def observe_pair(self, i, passed, valid):
        for axis, outcome in enumerate((passed, valid if passed else None)):
            if outcome is None:
                continue
            prediction = self.predictions.get(axis)
            base = .5 if prediction is None else prediction[0][i]
            self.observed[i, axis] = True
            self.residual[i, axis] = float(outcome) - base
            if prediction is not None and prediction[2][i]:
                local = prediction[1][i]
                self.evaluated[i, axis] = True
                self.gain[i, axis] = (base - outcome)**2 - (local - outcome)**2
        super().observe_pair(i, passed, valid)
        self.predictions.clear()

def measure(name, data, tasks=None):
    if tasks is None:
        tasks = [task(d["j"]) for d in data.values()]
    selector = HealingStrategySelector(allow_llm=True)
    vectors = [selector.context(t["diagnosis"], t["source"], 1) for t in tasks]
    affinity = affinities(tasks)
    if name == "K_archive":
        baseline = read(M / "K_extra.json")["records"]
    else:
        baseline = read(N / "scheduling" / f"{name}.json")["records"]
    conservative = read(N / "scheduling" / f"conservative_{name}.json")["records"]
    traces = []
    for seed in range(50):
        order = list(range(len(tasks)))
        random.Random(seed).shuffle(order)
        agent = ResidualSharing([tasks[i] for i in order], [vectors[i] for i in order], seed,
                                affinity[np.ix_(order, order)])
        pending = list(range(len(tasks)))
        trace = []
        for _ in range(32):
            pick = agent.choose(pending)
            pending.remove(pick)
            row = tasks[order[pick]]["id"]
            outcome = data[row]["r"]
            trace.append(dict(id=row, weights=agent.applied[pick].tolist()))
            agent.observe_pair(pick, outcome["clean"] is True, outcome["gate"])
        traces.append(trace)
    stats = {}
    for budget in (8, 16, 24, 32):
        totals = [metrics(data, trace[:budget])["valid"] for trace in traces]
        others = {arm: [metrics(data, row[arm][:budget])["valid"] for row in baseline]
                  for arm in ("off", "fixed", "adaptive")}
        others["conservative"] = [metrics(data, tr[:budget])["valid"] for tr in conservative]
        compare = {arm: dict(mean=mean(v), delta=mean(a-b for a,b in zip(totals,v)),
                             wins=sum(a>b for a,b in zip(totals,v)), ties=sum(a==b for a,b in zip(totals,v)),
                             losses=sum(a<b for a,b in zip(totals,v))) for arm,v in others.items()}
        stats[budget] = dict(mean=mean(totals), compare=compare,
                             fraction_shifted=mean(any(w > 0 for w in x["weights"])
                                                  for t in traces for x in t[:budget]))
    save(HERE / "sharing" / f"{name}.json", dict(budgets=stats, records=traces))
    print(name, stats[24], flush=True)

def k_archive():
    import sys
    sys.path.insert(0, str(HERE.parent / "L_Cart_Action_Gate"))
    from spree_sensitivity import model_inputs
    folder = HERE.parent / "K_Spree_Business_Requirements" / "study_complex"
    jobs = {p.stem: read(p) for p in sorted((folder / "fixtures").glob("*.json"))}
    data = {}
    for key, j in jobs.items():
        p, r = (read(folder / d / (key + ".json")) for d in ("replies", "measured"))
        assert p["fixture_hash"] == digest(j) and p["request_id"] == r["request_id"]
        data[key] = dict(j=j, p=dict(tokens=p["usage"]["total_tokens"]), r=dict(r, gate=r["gate_passed"]))
    return data, model_inputs(jobs)

if __name__ == "__main__":
    main = setup()
    _, structured = load_structured()
    for name, sample in [("M_main", main), ("N_structured_cart", structured), ("N_mixed", {**main, **structured})]:
        measure(name, sample)
    k_data, k_tasks = k_archive()
    measure("K_archive", k_data, k_tasks)
