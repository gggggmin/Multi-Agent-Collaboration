"""Leave one page type out of the replay of the archived Spree experiment."""
from collections import Counter
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
K_FOLDER = HERE.parent / "K_Spree_Business_Requirements"
sys.path.insert(0, str(K_FOLDER))
from analyze import BUDGETS, HealingStrategySelector, affinities, counts, replay
from g_fixtures import DATA, digest, read, save

LABELS = {
    "category": "搜索与分类结果",
    "detail": "商品详情",
    "basket": "购物车多个商品",
    "drawer": "购物车侧栏多个商品",
}


def model_inputs(fixtures):
    tasks = []
    for key, job in fixtures.items():
        lines = ["base = ''"]
        for item in job["items"]:
            lines.extend([f"page.goto(base + {'/products/'+item!r})", 'page.get_by_role("button").click()'])
        lines.append(f"page.goto(base + {job['route']!r})")
        for check in job["broken"]:
            lines.append(f"assert page.locator({check['selector']!r}).inner_text() == {check['expected']!r}")
        tasks.append(dict(
            id=key, family=job["family"], diagnosis=job["diagnosis"], source="\n".join(lines),
            contract="从目标商品字段精确校验商品名、美元金额，并排除邻近商品。" + LABELS[job["family"]],
        ))
    return tasks


def compare():
    torch.set_num_threads(1)
    fixtures = {p.stem: read(p) for p in sorted((DATA / "fixtures").glob("*.json"))}
    replies = {p.stem: read(p) for p in sorted((DATA / "replies").glob("*.json"))}
    outcomes = {p.stem: read(p) for p in sorted((DATA / "measured").glob("*.json"))}
    previous = read(DATA / "spree_analysis.json")
    assert len(fixtures) == len(replies) == len(outcomes) == 60
    assert fixtures.keys() == replies.keys() == outcomes.keys()
    for key, reply in replies.items():
        assert reply["fixture_hash"] == digest(fixtures[key])
        assert outcomes[key]["request_id"] == reply["request_id"]

    tasks = model_inputs(fixtures)
    encoder = HealingStrategySelector(allow_llm=True)
    vectors = [encoder.context(task["diagnosis"],task["source"],1) for task in tasks]
    similarity = affinities(tasks)
    feedback = {key: (r["clean"] is True, r["gate_passed"]) for key,r in outcomes.items()}
    results = {}
    for excluded in (None, "detail", "category", "basket", "drawer"):
        cohort = Counter(
            r["independent"] for key,r in outcomes.items() if fixtures[key]["family"] != excluded
        )
        traces = []
        for seed in range(50):
            order = list(range(len(tasks)))
            random.Random(seed).shuffle(order)
            order = [i for i in order if tasks[i]["family"] != excluded]
            ordered = [tasks[i] for i in order]
            features = [vectors[i] for i in order]
            weights = similarity[np.ix_(order, order)]
            pair = {
                name: replay(ordered, features, weights, feedback, active, seed)
                for name,active in (("disabled",False),("adaptive",True))
            }
            if excluded is None:
                assert pair == previous["records"][seed], seed
            traces.append(pair)
        summary = {}
        # 18/45 matches the full experiment's 24/60 selection fraction.
        for budget in sorted((*BUDGETS, 18)):
            metrics = [{
                name: counts(trace[:budget], outcomes, replies) for name,trace in pair.items()
            } for pair in traces]
            means = {
                arm: {k: mean(row[arm][k] for row in metrics) for k in metrics[0][arm]}
                for arm in metrics[0]
            }
            diffs = [row["adaptive"]["valid"]-row["disabled"]["valid"] for row in metrics]
            summary[budget] = dict(
                means=means, delta_valid=mean(diffs),
                wins_ties_losses=[sum(d>0 for d in diffs),diffs.count(0),sum(d<0 for d in diffs)],
            )
        label = excluded or "full"
        results[label] = dict(cohort=cohort, budgets=summary, traces=traces)
        print(label, cohort, summary[24], flush=True)
    save(HERE / "spree_template_sensitivity.json", results)


if __name__ == "__main__":
    compare()
