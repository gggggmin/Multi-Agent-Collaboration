"""Exploratory zero-call ranking using generic development perturbations."""
from collections import Counter
from copy import deepcopy
from collect_cart import FAMILIES, HERE, read, save
from relations import check, rule_pool, score, select

BUDGETS = (1,2,3,5,"all")


def lookup(job):
    return read(HERE/"trajectories"/f"{job['id']}.json")


def probes(row):
    base = row["clean"]
    for phase in ("mid", "after", "reload"):
        for field in ("total", "subtotal"):
            candidate = deepcopy(base)
            candidate[phase][field] += 1
            yield candidate
        for i in range(len(base[phase]["rows"])):
            for field in ("unit", "qty"):
                candidate = deepcopy(base)
                candidate[phase]["rows"][i][field] += 1
                yield candidate
            candidate = deepcopy(base)
            candidate[phase]["rows"].pop(i)
            yield candidate


def choose(dev, budget):
    pool = select(rule_pool(),"all",dev)
    fit_real = []
    fit_generated = []
    generated = [[*probes(row)] for row in dev]
    for rule in pool:
        fit_real.append({(i,k) for i,row in enumerate(dev) for k,t in row["faults"].items()
                         if not check(rule,t,row)})
        fit_generated.append({(i,k) for i,row in enumerate(dev) for k,t in enumerate(generated[i])
                              if not check(rule,t,row)})
    upto = len(pool) if budget=="all" else min(budget,len(pool))
    chosen, real, generated = [], set(), set()
    while len(chosen) < upto:
        chosen.append(max((i for i in range(len(pool)) if i not in chosen),
                          key=lambda i:(len(fit_real[i]-real),len(fit_generated[i]-generated),-i)))
        real |= fit_real[chosen[-1]]
        generated |= fit_generated[chosen[-1]]
    return [pool[i] for i in chosen]


def run():
    jobs = read(HERE/"plan.json")
    dev = {f:[lookup(j) for j in jobs if j["family"]==f and j["split"]=="development"] for f in FAMILIES}
    choices = {str(b):{f:choose(dev[f],b) for f in FAMILIES} for b in BUDGETS}
    save(HERE/"exploratory_rule_choices.json",choices)
    values = {}
    for b, pool in choices.items():
        total = Counter()
        for job in jobs:
            if job["split"] != "holdout":
                continue
            row = lookup(job)
            outcome = score(pool[job["family"]],row)
            total.update(dict(clean=int(outcome["clean"]),benign=len(outcome["benign"]),
                              killed=len(outcome["detected"]),total=len(row["faults"])))
        values[b] = total
    save(HERE/"exploratory_rule_diversity.json",values)
    print(values)


if __name__=="__main__":
    run()
