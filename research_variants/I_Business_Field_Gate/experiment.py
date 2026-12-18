"""Evaluate a field-bound intent gate and replay its feedback on the same saved faults."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean

import numpy as np
from playwright.sync_api import sync_playwright
import torch

from adaptive import VARIANTS, IntentVOIBandit, SimilarityBandit, affinities
from assessment import ratings
from heldout_fields import archived_scenarios, flask_template_controls, structured_controls
from legacy_gate import contract_for, exercise_legacy, field_gate_for_archive, money_row
from framework.rl.budgeted_healing import LLM, LOCAL_RULES, valid_repair
from framework.rl.contextual_healing_bandit import HealingStrategySelector

HERE = Path(__file__).resolve().parent
BUDGETS = (8, 16, 24, 32)
ARMS = ("old_off", "old_adaptive", "field_off", "field_adaptive")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_prior_versions():
    snapshot = read_json(HERE / "baseline_sha256.json")
    changed = []
    for name, expected in snapshot.items():
        path = VARIANTS / name
        if not path.is_file():
            changed.append(name)
            continue
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                changed.append(name)
    return {"total": len(snapshot), "unchanged": len(snapshot) - len(changed), "changed": changed}


def validate_candidates(rows):
    cache = Path.home() / "AppData" / "Local" / "ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    judge = deepcopy(ratings(rows))
    old, new, evaluations = {}, {}, {}
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context()
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            # Determine all gate results before looking at the held-out fixtures.
            for row in rows:
                key = row["id"]
                candidate = row["outcomes"][LLM]
                green = candidate["target_passed"] is True
                old_result = valid_repair(candidate)
                old[key] = (green, old_result)
                field_result = old_result
                if green and money_row(row):
                    evaluations[key] = field_gate_for_archive(page, row)
                    field_result = old_result and evaluations[key]["passed"]
                new[key] = (green, field_result)

            for row in rows:
                key = row["id"]
                if key in evaluations:
                    audit = exercise_legacy(page, row, archived_scenarios(contract_for(row)))
                    checks = audit["checks"]
                    if any(c["actual"] is None for c in checks):
                        status = "unresolved"
                    elif checks[0]["actual"] is not True:
                        status = "unresolved"
                    else:
                        status = "invalid" if any(c["actual"] is True for c in checks[1:]) else "supported"
                    evaluations[key]["heldout"] = audit
                    judge[key] = {
                        "status": status,
                        "reason": "independent holdout of current total, line subtotal and historical order summary",
                    }
            known_controls = structured_controls(page)
            actual_templates = flask_template_controls(page)
            return old, new, judge, evaluations, known_controls, actual_templates, browser.version
        finally:
            browser.close()


def confusion(feedback, judge, ids):
    counts = Counter((judge[key]["status"], feedback[key][1]) for key in ids if feedback[key][0])
    return {
        status: {"accepted": counts[status, True], "rejected": counts[status, False]}
        for status in ("supported", "invalid", "unresolved")
    }


def replay(tasks, vectors, weights, feedback, adaptive, seed):
    if adaptive:
        ranker = SimilarityBandit(tasks, vectors, seed, weights=weights, adaptive=True)
    else:
        ranker = IntentVOIBandit(tasks, vectors, seed, variant="no_family", voi_gamma=0)
    pending = list(range(len(tasks)))
    trace = []
    for _ in range(max(BUDGETS)):
        pick = ranker.choose(pending)
        pending.remove(pick)
        key = tasks[pick]["id"]
        green, allowed = feedback[key]
        ranker.observe_pair(pick, green, allowed)
        trace.append({"id": key, "target_passed": green, "accepted": allowed})
    return trace


def compare(traces, judge):
    results = {}
    for budget in BUDGETS:
        stats = {}
        for arm in ARMS:
            counts = []
            for pair in traces:
                chosen = [t["id"] for t in pair[arm][:budget] if t["accepted"]]
                state = Counter(judge[key]["status"] for key in chosen)
                counts.append({
                    "accepted": len(chosen),
                    "supported": state["supported"],
                    "invalid": state["invalid"],
                    "unresolved": state["unresolved"],
                })
            stats[arm] = {measure: mean(row[measure] for row in counts) for measure in counts[0]}
        comparisons = {}
        for left, right in (
            ("field_adaptive", "field_off"),
            ("old_adaptive", "old_off"),
            ("field_adaptive", "old_adaptive"),
            ("field_off", "old_off"),
        ):
            delta = [
                sum(a["accepted"] and judge[a["id"]]["status"] == "supported" for a in row[left][:budget])
                - sum(b["accepted"] and judge[b["id"]]["status"] == "supported" for b in row[right][:budget])
                for row in traces
            ]
            comparisons[f"{left}_minus_{right}"] = {
                "delta_supported": mean(delta),
                "wins_ties_losses": [sum(d > 0 for d in delta), delta.count(0), sum(d < 0 for d in delta)],
            }
        results[budget] = {"means": stats, "comparisons": comparisons}
    return results


def run():
    torch.set_num_threads(1)
    source = VARIANTS / "Live_LLM_Hard_Healing" / "results_live_48.json"
    rows = read_json(source)["matrix"]
    assert len(rows) == len({row["id"] for row in rows}) == 48
    assert all(not valid_repair(r["outcomes"].get(LOCAL_RULES.get(r["diagnosis"]["category"]), {})) for r in rows)
    past = read_json(VARIANTS / "H_Adaptive_Intent" / "results.json")
    past_judge = ratings(rows)
    old, new, judge, evaluation, controls, actual_templates, browser = validate_candidates(rows)
    assert all(not accepted or old[key][1] for key, (_, accepted) in new.items())
    assert all(new[key] == old[key] for key in old if key not in evaluation)
    print("Money cohort:", confusion(old, judge, evaluation), confusion(new, judge, evaluation), flush=True)
    print("Full cohort:", confusion(old, judge, old), confusion(new, judge, new), flush=True)
    print("Structured controls:", Counter((c["expected"], c["actual"]) for c in controls), "Chromium", browser, flush=True)
    print("Flask template controls:", Counter((c["expected"], c["actual"]) for c in actual_templates), flush=True)

    # Oracle labels are excluded from tasks and used only after every trace is generated.
    tasks = [{key: r[key] for key in ("id", "diagnosis", "source", "contract", "family")} for r in rows]
    encoder = HealingStrategySelector(allow_llm=True)
    vectors = [encoder.context(
        task["diagnosis"], task["source"], 1 + bool(LOCAL_RULES.get(task["diagnosis"]["category"])),
    ) for task in tasks]
    weights = affinities(tasks)
    traces = []
    for seed in range(50):
        order = list(range(len(tasks)))
        random.Random(seed).shuffle(order)
        ordered = [tasks[i] for i in order]
        features = [vectors[i] for i in order]
        ordered_weights = weights[np.ix_(order, order)]
        trace = {}
        for arm in ARMS:
            trace[arm] = replay(ordered, features, ordered_weights, old if arm.startswith("old_") else new,
                                arm.endswith("_adaptive"), seed)
        for arm in ("off", "adaptive"):
            previous = past["traces"][seed][arm]["trace"]
            assert [(x["id"], x["accepted"]) for x in previous] == [
                (x["id"], x["accepted"]) for x in trace["old_" + arm]
            ], (seed, arm)
        traces.append(trace)
        if (seed + 1) % 10 == 0:
            print(f"Replayed {seed + 1}/50 paired orderings", flush=True)

    metrics = compare(traces, judge)
    for budget, vals in metrics.items():
        print(budget, vals, flush=True)
    payload = {
        "chromium": browser,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "orders": len(traces),
        "versions": check_prior_versions(),
        "money_cohort": {
            "old": confusion(old, judge, evaluation),
            "field": confusion(new, judge, evaluation),
        },
        "full_cohort": {"old": confusion(old, judge, old), "field": confusion(new, judge, new)},
        "full_cohort_h_judgment": {
            "old": confusion(old, past_judge, old), "field": confusion(new, past_judge, new),
        },
        "judge": judge, "money_probes": evaluation,
        "structured_controls": controls, "flask_template_controls": actual_templates,
        "metrics": metrics, "traces": traces,
    }
    temporary = HERE / "results.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    temporary.replace(HERE / "results.json")


if __name__ == "__main__":
    run()
