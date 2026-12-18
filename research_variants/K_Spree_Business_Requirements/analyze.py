"""Paired budget replay on saved real Spree candidates and certification results."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(VARIANTS / "I_Business_Field_Gate"))
from experiment import BUDGETS, replay
from adaptive import affinities
from framework.rl.contextual_healing_bandit import HealingStrategySelector
from g_fixtures import DATA, digest, read, save


def previous_integrity():
    baseline = read(HERE / "baseline_sha256.json")
    changed = []
    for name, original in baseline.items():
        path = VARIANTS / name
        if not path.is_file():
            changed.append(name)
            continue
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != original:
                changed.append(name)
    return dict(total=len(baseline), unchanged=len(baseline)-len(changed), changed=changed)


def counts(trace, outcomes, replies):
    measured = [outcomes[item["id"]] for item in trace]
    accepted = [item for item in measured if item["gate_passed"]]
    return dict(
        valid=sum(item["independent"] == "supported" for item in accepted),
        missed=sum(item["independent"] == "invalid" for item in accepted),
        rejected_valid=sum(item["independent"] == "supported" and not item["gate_passed"] for item in measured),
        uncertain_accepted=sum(item["independent"] == "uncertain" for item in accepted),
        calls=len(trace),
        tokens=sum(replies[item["id"]]["usage"].get("total_tokens", 0) for item in trace),
    )


def distribution(outcomes):
    counter = Counter((item["independent"], item["gate_passed"]) for item in outcomes)
    return {
        status: {"accepted":counter[(status, True)], "rejected":counter[(status, False)]}
        for status in ("supported", "invalid", "uncertain", "execution_failure")
    }


def run():
    torch.set_num_threads(1)
    fixtures = {p.stem:read(p) for p in sorted((DATA/"fixtures").glob("*.json"))}
    replies = {p.stem:read(p) for p in sorted((DATA/"replies").glob("*.json"))}
    outcomes = {p.stem:read(p) for p in sorted((DATA/"measured").glob("*.json"))}
    missing = sorted(set(fixtures) - set(outcomes))
    if set(fixtures) != set(replies) or set(fixtures) != set(outcomes):
        raise ValueError(f"Incomplete study coverage. Missing evaluations: {missing}")
    assert len(outcomes) >= max(BUDGETS), "At least 32 verified candidates are needed for the fixed budgets"
    keys = sorted(outcomes)
    for key in keys:
        assert outcomes[key]["request_id"] == replies[key]["request_id"]
        assert replies[key]["fixture_hash"] == digest(fixtures[key])
    tasks = [
        dict(
            id=key, family=fixtures[key]["family"], source=fixtures[key]["source"],
            diagnosis=fixtures[key]["diagnosis"],
            contract="从目标商品字段精确校验商品名、美元金额，并排除邻近商品。",
        ) for key in keys
    ]
    # Preserve the H algorithm and feature weights. Category and detail pages
    # differ by rendered business workflow observed before any repair.
    for task in tasks:
        job = fixtures[task["id"]]
        label = {"category":"搜索与分类结果", "detail":"商品详情",
                 "basket":"购物车多个商品", "drawer":"购物车侧栏多个商品"}[job["family"]]
        task["contract"] += label
        # The old affinity builder parses Python AST. Encode the actual page
        # navigation, setup steps and structured selectors as Python syntax;
        # this text is consumed only as pre-repair features, never executed.
        route = job["route"]
        lines = ["base = ''"]
        for item in job["items"]:
            lines.extend([f"page.goto(base + {'/products/'+item!r})", 'page.get_by_role("button").click()'])
        lines.append(f"page.goto(base + {route!r})")
        for check in job["broken"]:
            lines.append(f"assert page.locator({check['selector']!r}).inner_text() == {check['expected']!r}")
        task["source"] = "\n".join(lines)

    encoder = HealingStrategySelector(allow_llm=True)
    vectors = [encoder.context(task["diagnosis"], task["source"], 1) for task in tasks]
    affinity = affinities(tasks)
    feedback = {key:(outcomes[key]["clean"] is True,outcomes[key]["gate_passed"]) for key in keys}
    records = []
    for seed in range(50):
        order = list(range(len(tasks)))
        random.Random(seed).shuffle(order)
        ordered = [tasks[i] for i in order]
        ordered_vecs = [vectors[i] for i in order]
        blocks = affinity[np.ix_(order, order)]
        records.append({
            name:replay(ordered, ordered_vecs, blocks, feedback, switch, seed)
            for name, switch in (("disabled", False),("adaptive", True))
        })

    summary = {}
    for budget in BUDGETS:
        by_run = [
            {k:counts(trace[:budget],outcomes,replies) for k,trace in pair.items()}
            for pair in records
        ]
        means = {
            name:{metric:mean(row[name][metric] for row in by_run) for metric in by_run[0][name]}
            for name in ("disabled","adaptive")
        }
        delta = [row["adaptive"]["valid"]-row["disabled"]["valid"] for row in by_run]
        summary[budget] = dict(
            means=means, delta_valid=mean(delta), wins_ties_losses=[sum(d>0 for d in delta),
                                     delta.count(0),sum(d<0 for d in delta)],
        )
    by_family = {
        family:distribution([outcomes[key] for key in keys if fixtures[key]["family"]==family])
        for family in sorted({fixtures[key]["family"] for key in keys})
    }
    weak = sum(
        any(p["weak_control"] is True and p["expected"] is False for p in outcomes[key]["probes"]["heldout"])
        and any(p["weak_control"] is True and p["expected"] is False for p in outcomes[key]["probes"]["gate"])
        for key in keys
    )
    result = dict(
        measured=len(outcomes), fixtures=len(fixtures), replies=len(replies), missing=missing,
        blocks=len({fixtures[key]["block"] for key in keys}),
        models=sorted({replies[key]["model"] for key in keys}),
        token_total=sum(reply["usage"].get("total_tokens",0) for reply in replies.values()),
        full=distribution(outcomes.values()), by_family=by_family, weak_controls_detected=weak,
        budgets=summary, records=records, versions=previous_integrity(),
    )
    save(DATA/"spree_analysis.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="records"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    run()
