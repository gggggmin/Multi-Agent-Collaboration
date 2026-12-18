"""Paired comparison that changes only access to page-template labels."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import torch

from innovation2_intent_voi import dispatch_intent_voi
from experiments.run_healing_scheduler_study import _check, evaluator
from framework.rl.budgeted_healing import repair_batch, valid_repair

CATEGORIES = ("locator", "timeout", "assertion", "data", "syntax", "import")
CATEGORY_BIAS = (-0.65, 0.45, -0.2, 0.1, 0.3, 0.15)
STRENGTHS = {"no_template_signal": 0.0, "moderate": 0.7, "strong": 1.5}
SEEDS = range(31020, 31100)
BUDGETS = (12, 24, 36)

def make_batch(seed: int, strength: float) -> list[dict]:
    rng = np.random.default_rng(seed)
    effects = rng.normal(size=12)
    effects = (effects - effects.mean()) / max(effects.std(), 1e-9)
    layout = rng.permutation(np.repeat(np.arange(12), 10))
    categories = rng.permutation(np.tile(np.arange(6), 20))
    draw = rng.random((len(layout), 4))
    result = []
    for i, (family, cat) in enumerate(zip(layout, categories)):
        category = CATEGORIES[cat]
        template = f"page-{family:02d}"
        # All arms share candidates; template signal is conveyed only by labels on pending jobs.
        probability = 1 / (1 + np.exp(-(strength * effects[family] + CATEGORY_BIAS[cat])))
        u, invalid, local, texture = draw[i]
        kind = "ok" if u < probability else "spurious" if invalid < .35 else "fail"
        outcomes = {"llm_rewrite": _check(kind)}
        if category in ("locator", "timeout"):
            outcomes[f"rule_{category}"] = _check("ok" if local < .35 else "fail")
        source = "target.wait_for()\n" * (1 + int(texture * 10))
        source += "assert target.is_visible()\n" if texture < .45 else "assert actual == expected\n"
        result.append(dict(id=int(i),family=template,
                           diagnosis=dict(category=category,locator_type="css" if texture < .4 else "role"),
                           source=source,outcomes=outcomes))
    return result

def permute_labels(tasks: list[dict], seed: int) -> list[dict]:
    placebo = [t.copy() for t in tasks]
    rng = random.Random(seed + 70000)
    for category in CATEGORIES:
        indices = [i for i,t in enumerate(tasks) if t["diagnosis"]["category"] == category]
        labels = [tasks[i]["family"] for i in indices]
        rng.shuffle(labels)
        for i,label in zip(indices,labels):
            placebo[i]["family"] = label
    return placebo

def dispatch(tasks, budget, seed, *, share):
    r = dispatch_intent_voi(tasks,budget,seed,evaluator,variant="no_voi",enable_family=share)
    assert r["calls"] == r["spent"] == budget
    trace = r["trace"]
    assert len({idx for idx,_,_ in trace}) == budget
    assert all(ok == true_ok == int(valid_repair(tasks[idx]["outcomes"]["llm_rewrite"]))
               for idx,ok,true_ok in trace)
    assert r["true_valid_repairs"] == r["local_count"] + sum(x[2] for x in trace)
    return r["true_valid_repairs"],[x[0] for x in trace]

def difference(diffs):
    diffs = np.asarray(diffs,dtype=float)
    rng = np.random.default_rng(1965)
    index = rng.integers(len(diffs), size=(10000,len(diffs)))
    lo,hi = np.percentile(diffs[index].mean(axis=1),[2.5,97.5])
    return {"delta":float(diffs.mean()),"ci95":[float(lo),float(hi)],
            "wins":int(sum(diffs>0)),"ties":int(sum(diffs==0)),"losses":int(sum(diffs<0))}

def run(out: Path) -> None:
    torch.set_num_threads(1)
    rows = []
    for condition,strength in STRENGTHS.items():
        for seed in SEEDS:
            tasks = make_batch(seed,strength)
            placebo = permute_labels(tasks,seed)
            task_hash = hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
            for budget in BUDGETS:
                full,full_ids = dispatch(tasks,budget,seed,share=True)
                no_family,no_ids = dispatch(tasks,budget,seed,share=False)
                shuffled,shuffle_ids = dispatch(placebo,budget,seed,share=True)
                results = dict(template=full,no_family=no_family,shuffled=shuffled)
                for baseline in ("greedy","budget_transfer"):
                    repair = repair_batch(tasks,evaluator,budget,policy=baseline)
                    assert repair["llm_calls"] == budget
                    results[baseline] = repair["valid_repairs"]
                rows.append(dict(condition=condition,seed=seed,budget=budget,dataset_hash=task_hash,
                                 counts=results,selected=dict(template=full_ids,no_family=no_ids,shuffled=shuffle_ids)))
        print(condition,"completed",flush=True)
    summary = {}
    for condition in STRENGTHS:
        summary[condition] = {}
        for budget in BUDGETS:
            pairs = [x["counts"] for x in rows if x["condition"]==condition and x["budget"]==budget]
            means = {k:float(np.mean([r[k] for r in pairs])) for k in pairs[0]}
            comparisons = {k:difference([r["template"]-r[k] for r in pairs]) for k in means if k!="template"}
            summary[condition][budget] = dict(means=means,comparisons=comparisons)
    def effects(condition):
        return [r["counts"]["template"]-r["counts"]["no_family"] for r in rows
                if r["condition"]==condition and r["budget"]==24]
    interaction = difference(np.asarray(effects("strong"))-effects("no_template_signal"))
    out.mkdir(exist_ok=True)
    (out/"template_feedback.json").write_text(
        json.dumps(dict(summary=summary,interaction_b24=interaction,rows=rows),indent=2),encoding="utf8")
    print(summary,flush=True)
    print("interaction at 24:",interaction,flush=True)

if __name__=="__main__":
    run(Path(__file__).resolve().parent/"study_independent")
