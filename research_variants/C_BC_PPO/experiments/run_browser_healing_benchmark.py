"""Measure functional test repair on the local Flask storefront with Chromium."""

import argparse
import json
import random
import sys
import traceback
from pathlib import Path
from statistics import mean
from time import perf_counter

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.rl.contextual_healing_bandit import (
    HealingStrategySelector, cost_sensitive_healing_reward,
)
from framework.self_healing import ErrorDiagnoser, HealingAgent


PRODUCTS = (
    ("MateBook", "华为MateBook X Pro"),
    ("MacBook", "Apple MacBook Air M3"),
    ("iPhone", "iPhone 16 Pro"),
    ("Samsung", "Samsung Galaxy S25"),
)
SEARCH_BUTTON = 'page.get_by_role("button", name="搜索").click()'
FAULTS = {
    "locator": (SEARCH_BUTTON, 'page.locator("button[type=\'submit\']").click()'),
    "timeout": ("timeout=1000", "timeout=2"),
    "assertion": ("assert product.is_visible()", "assert not product.is_visible()"),
    "data": ('sample["query"]', 'sample["query_missing"]'),
    "syntax": ("def check(page):", "def check(page)"),
    "import": ("from urllib.parse import quote", "from urllib.parze import quote"),
}


def source_for(base_url, query, expected):
    # The timer exercises real Playwright waiting while keeping the delay repeatable.
    return f'''
from urllib.parse import quote

def check(page):
    sample = {{"query": {query!r}, "expected": {expected!r}}}
    page.goto({base_url!r} + "/?keyword=" + quote(sample["query"]))
    page.goto({base_url!r})
    page.evaluate("""() => setTimeout(() => {{
        const signal = document.createElement('span');
        signal.id = 'test-ready';
        signal.textContent = 'Ready';
        document.body.appendChild(signal);
    }}, 180) && undefined""")
    page.locator("#test-ready").wait_for(timeout=1000)
    page.locator("input[name='keyword']").fill(sample["query"])
    {SEARCH_BUTTON}
    product = page.get_by_text(sample["expected"], exact=True)
    product.wait_for(timeout=1000)
    assert product.is_visible()
    assert page.locator("input[name='keyword']").input_value() == sample["query"]
'''


def execute(browser, source):
    started = perf_counter()
    namespace = {}
    try:
        exec(compile(source, "<local-functional-test>", "exec"), namespace)
        page = browser.new_page()
        try:
            namespace["check"](page)
        finally:
            page.context.close()
    except (AssertionError, ImportError, KeyError, SyntaxError, RuntimeError) as exc:
        error = "".join(traceback.format_exception_only(exc)).strip()
    except Exception as exc:
        from playwright.sync_api import Error

        if not isinstance(exc, Error):
            raise
        error = "".join(traceback.format_exception_only(exc)).strip()
    else:
        error = ""
    return {
        "success": not error,
        "error": error,
        "execution_ms": round(1000 * (perf_counter() - started), 3),
    }


def collect(browser, base_url):
    healer, diagnoser = HealingAgent(), ErrorDiagnoser()
    actions = HealingStrategySelector().strategies
    rows = []
    for query, expected in PRODUCTS:
        clean_source = source_for(base_url, query, expected)
        healthy = execute(browser, clean_source)
        if not healthy["success"]:
            raise RuntimeError(f"Healthy control failed for {query}: {healthy['error']}")
        for category, (old, new) in FAULTS.items():
            if old not in clean_source:
                raise RuntimeError(f"Missing mutation anchor: {old}")
            broken = clean_source.replace(old, new, 1)
            failure = execute(browser, broken)
            if failure["success"]:
                raise RuntimeError(f"Mutation did not fail: {query}/{category}")
            diagnosis = diagnoser.diagnose({"success": False, "stderr": failure["error"]})
            outcomes = {}
            for strategy in actions:
                start = perf_counter()
                candidate = healer.propose_repair(strategy, broken, diagnosis)
                proposal_ms = round((perf_counter() - start) * 1000, 3)
                verification = execute(browser, candidate) if candidate else None
                outcomes[strategy] = {
                    "candidate_produced": bool(candidate),
                    "proposal_ms": proposal_ms,
                    "verification": verification,
                    "success": bool(verification and verification["success"]),
                }
            rows.append({
                "query": query, "category": category, "healthy": healthy, "fault": failure,
                "diagnosis": diagnosis, "source": broken, "outcomes": outcomes,
            })
    return rows


def verify_online_feedback(browser, rows):
    locator_fault = next(row for row in rows if row["category"] == "locator")
    healer = HealingAgent()
    selector = HealingStrategySelector()
    result = healer.heal_contextually(
        locator_fault["source"], locator_fault["diagnosis"], selector,
        lambda candidate: execute(browser, candidate),
    )
    return {
        "scenario": locator_fault["query"],
        "success": result["success"],
        "attempts": result["history"],
        "bandit_after_verification": selector.bandit.get_stats(),
    }


def compare(rows, seeds, *, include_llm=False):
    results = []
    policies = ["fixed_rule", "cost_sensitive_linucb", "always_locator"]
    if include_llm:
        policies.append("always_llm")
    for seed in range(seeds):
        events = list(rows)
        random.Random(seed).shuffle(events)
        selector = HealingStrategySelector(allow_llm=include_llm)
        outcomes = {policy: [] for policy in policies}
        for event in events:
            diagnosis = event["diagnosis"]
            vector = selector.context(diagnosis, event["source"], 1)
            fixed = {"locator": "rule_locator", "timeout": "rule_timeout"}.get(
                diagnosis["category"], "fallback"
            )
            selected = {
                "fixed_rule": fixed,
                "cost_sensitive_linucb": selector.bandit.select_strategy(vector),
                "always_locator": "rule_locator",
            }
            if include_llm:
                selected["always_llm"] = "llm_rewrite"
            for policy, strategy in selected.items():
                success = event["outcomes"][strategy]["success"]
                cost = selector.COSTS[strategy]
                if policy == "cost_sensitive_linucb":
                    reward = selector.observe(strategy, vector, success)
                else:
                    reward = cost_sensitive_healing_reward(
                        success=success, regression_passed=success, normalized_cost=cost
                    )
                outcomes[policy].append({
                    "query": event["query"], "category": event["category"],
                    "strategy": strategy, "success": success, "reward": reward, "cost": cost,
                })
        results.append({"seed": seed, "policies": outcomes})
    aggregate = {}
    for policy in results[0]["policies"]:
        observations = [observation for r in results for observation in r["policies"][policy]]
        aggregate[policy] = {
            "success_rate": mean(row["success"] for row in observations),
            "mean_reward": mean(row["reward"] for row in observations),
            "mean_normalized_cost": mean(row["cost"] for row in observations),
        }
    return results, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=5057, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", default=10, type=int)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    base_url = f"http://127.0.0.1:{args.port}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        rows = collect(browser, base_url)
        online_feedback = verify_online_feedback(browser, rows)
        version = browser.version
        browser.close()
    replays, aggregate = compare(rows, args.seeds)
    report = {
        "benchmark": "functional_failure_injection_measured_in_chromium_then_policy_replay",
        "base_url": base_url, "browser_version": version,
        "unique_faults": len(rows),
        "correctly_diagnosed": sum(r["category"] == r["diagnosis"]["category"] for r in rows),
        "replay_seeds": args.seeds, "decisions_per_policy_per_seed": len(rows),
        "online_feedback_check": online_feedback,
        "limitations": [
            "One storefront and four product-search scenarios.",
            "Syntax, import and data failures can occur before browser steps execute.",
            "One action per fault; the fixed rules and LinUCB share three local actions.",
            "Replays use the same measured fault matrix and are not new browser samples.",
            "No LLM repair; normalized costs are assigned weights, not billing.",
        ],
        "aggregate": aggregate, "faults": rows, "replays": replays,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("unique_faults", "correctly_diagnosed", "aggregate")}, indent=2))


if __name__ == "__main__":
    main()
