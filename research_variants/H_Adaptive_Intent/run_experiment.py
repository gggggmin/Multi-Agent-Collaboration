"""Paired offline evaluation on archived DeepSeek patches."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from adaptive import (
    VARIANTS, IntentVOIBandit, SimilarityBandit, affinities, target_page,
)
from assessment import monetary_probes, ratings
from framework.rl.budgeted_healing import LLM, LOCAL_RULES, valid_repair
from framework.rl.contextual_healing_bandit import HealingStrategySelector

HERE = Path(__file__).resolve().parent
BUDGETS = (8, 16, 24, 32)
ARMS = ("off", "page", "original", "fixed", "adaptive", "permuted", "adaptive_target")


def check_prior_versions():
    original = json.loads((HERE / "baseline_sha256.json").read_text(encoding="utf8"))
    mismatches = []
    for name, digest in original.items():
        file = VARIANTS / name
        if not file.is_file():
            mismatches.append(name)
            continue
        with file.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                mismatches.append(name)
    return len(original) - len(mismatches), mismatches


def replay(tasks, candidates, vectors, weights, seed, arm):
    tasks = [dict(task) for task in tasks]
    if arm == "page":
        for task in tasks:
            task["family"] = target_page(task["source"])
    if arm in {"off", "page", "original"}:
        bandit = IntentVOIBandit(
            tasks, vectors, seed, variant="no_family" if arm == "off" else "full", voi_gamma=0,
        )
    else:
        if arm == "permuted":
            indices = list(range(len(tasks)))
            random.Random(seed + 7921).shuffle(indices)
            weights = weights[np.ix_(indices, indices)]
        bandit = SimilarityBandit(tasks, vectors, seed, weights=weights, adaptive=arm != "fixed")

    pending = list(range(len(tasks)))
    trace = []
    for _ in range(max(BUDGETS)):
        i = bandit.choose(pending)
        pending.remove(i)
        candidate = candidates[tasks[i]["id"]]
        green = candidate["target_passed"] is True
        accepted = green if arm == "adaptive_target" else valid_repair(candidate)
        bandit.observe_pair(i, green, accepted)
        trace.append({"id": tasks[i]["id"], "accepted": accepted})
    sharing = [bandit.sharing_weight(head) for head in (0, 1)] if isinstance(bandit, SimilarityBandit) else None
    return {"trace": trace, "sharing": sharing}


def summarize(traces, judge, budget):
    counts = {}
    for arm in ARMS:
        per_order = []
        for trace in traces:
            accepted = [item["id"] for item in trace[arm]["trace"][:budget] if item["accepted"]]
            outcomes = Counter(judge[key]["status"] for key in accepted)
            per_order.append({
                "original_accepts": len(accepted),
                "independently_supported": outcomes["supported"],
                "known_invalid_accepted": outcomes["invalid"],
                "unresolved_accepted": outcomes["unresolved"],
            })
        counts[arm] = per_order
    means = {arm: {k: mean(row[k] for row in runs) for k in runs[0]} for arm, runs in counts.items()}
    differences = {}
    for arm in ("off", "page", "original", "fixed", "permuted", "adaptive_target"):
        diff = [
            a["independently_supported"] - b["independently_supported"]
            for a, b in zip(counts["adaptive"], counts[arm])
        ]
        differences[arm] = {
            "mean": mean(diff),
            "wins_ties_losses": [sum(d > 0 for d in diff), diff.count(0), sum(d < 0 for d in diff)],
        }
    return {"means": means, "adaptive_minus": differences, "per_order": counts}


def browser_probes(rows):
    """Run only fixture checks in the installed Playwright browser."""
    from playwright.sync_api import sync_playwright

    local_cache = Path.home() / "AppData" / "Local" / "ms-playwright"
    if local_cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(local_cache))
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context()
            context.route("**/*", lambda route: route.abort())
            return {"browser": browser.version, "probes": monetary_probes(rows, context.new_page())}
        finally:
            browser.close()


def main(chromium=False, probes_only=False):
    torch.set_num_threads(1)
    source = VARIANTS / "Live_LLM_Hard_Healing" / "results_live_48.json"
    original = json.loads(source.read_text(encoding="utf8"))
    rows = original["matrix"]
    assert len({r["id"] for r in rows}) == len(rows) == 48
    judge = ratings(rows)
    if chromium or probes_only:
        browser_records = browser_probes(rows)
        (HERE / "chromium_probes.json").write_text(json.dumps(browser_records, ensure_ascii=False, indent=2), encoding="utf8")
        if probes_only:
            return
        probes = browser_records["probes"]
    else:
        probes = monetary_probes(rows)

    candidates = {r["id"]: r["outcomes"][LLM] for r in rows}
    assert all(not valid_repair(r["outcomes"].get(LOCAL_RULES.get(r["diagnosis"]["category"]), {})) for r in rows)
    scores = Counter()
    for key, candidate in candidates.items():
        if candidate["target_passed"]:
            scores[(judge[key]["status"], valid_repair(candidate))] += 1
    confusion = {
        status: {"accepted": scores[status, True], "rejected": scores[status, False]}
        for status in ("supported", "invalid", "unresolved")
    }
    print("Independent review:", confusion, flush=True)

    tasks = [{key: r[key] for key in ("id", "diagnosis", "source", "contract", "family")} for r in rows]
    weights = affinities(tasks)
    assert np.all((weights >= 0) & (weights <= 1))
    assert np.array_equal(weights, weights.T) and np.all(np.diag(weights) == 0)
    encoder = HealingStrategySelector(allow_llm=True)
    vectors = [
        encoder.context(
            task["diagnosis"], task["source"], 1 + bool(LOCAL_RULES.get(task["diagnosis"]["category"])),
        )
        for task in tasks
    ]
    traces = []
    for seed in range(50):
        indices = list(range(len(tasks)))
        random.Random(seed).shuffle(indices)
        order = [tasks[i] for i in indices]
        features = [vectors[i] for i in indices]
        kernel = weights[np.ix_(indices, indices)]
        traces.append({arm: replay(order, candidates, features, kernel, seed, arm) for arm in ARMS})
        if (seed + 1) % 10 == 0:
            print(f"completed {seed + 1}/50 orders", flush=True)
    results = {b: summarize(traces, judge, b) for b in BUDGETS}
    for budget, summary in results.items():
        print(budget, summary["means"], flush=True)
    prior_count, prior_mismatches = check_prior_versions()
    report = {
        "source": str(source.relative_to(VARIANTS)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "orders": len(traces),
        "probe_mode": "Chromium-rendered fixture" if chromium else "text fixture",
        "probes": probes,
        "judgments": judge,
        "confusion": confusion,
        "budget_results": results,
        "traces": traces,
        "unchanged_files": prior_count,
        "prior_mismatches": prior_mismatches,
    }
    temporary = HERE / "results.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temporary, HERE / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromium", action="store_true")
    parser.add_argument("--probes-only", action="store_true")
    args = parser.parse_args()
    main(args.chromium, args.probes_only)
