"""Add non-monetary business contracts and replay the same saved repair candidates."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from playwright.sync_api import sync_playwright
import torch

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
FIELD_VERSION = VARIANTS / "I_Business_Field_Gate"
sys.path.insert(0, str(FIELD_VERSION))
from experiment import ARMS, compare, confusion, replay
from adaptive import affinities
from framework.rl.budgeted_healing import LLM, LOCAL_RULES, valid_repair
from framework.rl.contextual_healing_bandit import HealingStrategySelector

from archive_assertions import observe_patch
from business_gate import gate_cases, observe_requirements, render, requirement_for
from holdout import heldout_cases, positive_and_negative_controls


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_prior_versions():
    original = read(HERE / "baseline_sha256.json")
    changed = [path for path, sha in original.items() if not (VARIANTS / path).is_file()
               or hashlib.sha256((VARIANTS / path).read_bytes()).hexdigest() != sha]
    return {"total": len(original), "unchanged": len(original) - len(changed), "changed": changed}


def make_url(case):
    return "https://fixture.test" + case["path"]


def checks(page, requirement, scenarios, row=None):
    verdicts = []
    for case in scenarios:
        page.set_content(render(case))
        url = make_url(case)
        actual = observe_requirements(page, url, requirement)
        assert actual is case["expected"], (requirement, case["name"], actual)
        if row is not None:
            candidate, reason = observe_patch(row, requirement, page, url)
        else:
            candidate, reason = actual, ""
        verdicts.append(dict(case=case, actual=candidate, reason=reason))
    return verdicts


def audit_status(verdicts):
    positive = [c for c in verdicts if c["case"]["expected"]]
    negative = [c for c in verdicts if not c["case"]["expected"]]
    # An observed counterexample requires at least one healthy positive run.
    if not any(c["actual"] is True for c in positive):
        return "unresolved"
    if any(c["actual"] is True for c in negative):
        return "invalid"
    if all(c["actual"] is c["case"]["expected"] for c in verdicts):
        return "supported"
    return "unresolved"


def validate(rows, i_version):
    cache = Path.home() / "AppData" / "Local" / "ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    judge = deepcopy(i_version["judge"])
    old, new, review = {}, {}, {}
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context()
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            gated_rows = []
            for row in rows:
                key = row["id"]
                candidate = row["outcomes"][LLM]
                green = candidate["target_passed"] is True
                prior_pass = valid_repair(candidate)
                if key in i_version["money_probes"]:
                    prior_pass = prior_pass and i_version["money_probes"][key]["passed"]
                old[key] = new[key] = (green, prior_pass)
                requirement = requirement_for(row)
                if green and requirement and prior_pass:
                    records = checks(page, requirement, gate_cases(requirement), row)
                    passed = all(c["actual"] is c["case"]["expected"] for c in records)
                    new[key] = (green, passed)
                    review[key] = {"kind": requirement.kind, "gate": records, "passed": passed}
                    gated_rows.append((row, requirement))

            # Review the same candidates under separate templates and perturbations.
            for row, requirement in gated_rows:
                key = row["id"]
                cases = checks(page, requirement, heldout_cases(requirement), row)
                status = audit_status(cases)
                review[key]["independent"] = cases
                review[key]["independent_status"] = status
                judge[key] = dict(status=status, reason="held-out business response probes")

            controls = []
            for requirement, case in positive_and_negative_controls():
                controls.append(dict(requirement=vars(requirement), **checks(page, requirement, [case])[0]))
            return old, new, judge, review, controls, browser.version
        finally:
            browser.close()


def run():
    torch.set_num_threads(1)
    source = VARIANTS / "Live_LLM_Hard_Healing" / "results_live_48.json"
    i_version = read(FIELD_VERSION / "results.json")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == i_version["source_sha256"]
    rows = read(source)["matrix"]
    old, new, judge, review, controls, browser = validate(rows, i_version)
    changed = {name for name in old if old[name] != new[name]}
    cohort = {key: confusion(value, judge, review) for key, value in (("i_gate", old), ("j_gate", new))}
    full = {key: confusion(value, judge, old) for key, value in (("i_gate", old), ("j_gate", new))}
    print("Rejection results", cohort, "Full set", full, flush=True)
    print("Changed", sorted(changed), flush=True)
    print("Chromium", browser, "control truths", dict(Counter(c["case"]["expected"] for c in controls)), flush=True)

    # Only pre-repair features reach the ranker. Outcomes are read at query time.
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
        outcome = {}
        for arm in ARMS:
            feedback = old if arm.startswith("old_") else new
            outcome[arm] = replay(ordered, features, ordered_weights, feedback, arm.endswith("_adaptive"), seed)
        for suffix in ("off", "adaptive"):
            assert outcome["old_" + suffix] == i_version["traces"][seed]["field_" + suffix]
        traces.append(outcome)
        if (seed + 1) % 10 == 0:
            print(f"Replayed {seed + 1}/50 paired orderings", flush=True)

    metrics = compare(traces, judge)
    for budget, result in metrics.items():
        print(budget, result["means"], result["comparisons"]["field_adaptive_minus_field_off"], flush=True)
    result = dict(
        source_sha256=i_version["source_sha256"], browser=browser, orders=len(traces),
        versions=check_prior_versions(), newly_rejected=sorted(changed),
        new_cohort_confusion=cohort, full_confusion=full, evaluations=review,
        judge=judge, controls=controls, metrics=metrics, traces=traces,
    )
    tmp = HERE / "results.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(HERE / "results.json")


if __name__ == "__main__":
    run()
