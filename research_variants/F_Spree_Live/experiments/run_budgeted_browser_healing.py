"""Measure cross-storefront repair evidence and replay equal-call budgets."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from playwright.sync_api import sync_playwright

from run_browser_healing_benchmark import FAULTS, PRODUCTS, execute, source_for
from run_live_browser_repair import propose, validate_patch
from run_spree_smoke import URL
from spree_repair_samples import Scenario, expanded_spree_scenarios, inject_fault
from config import LLM_API_KEY, LLM_MODEL, LLM_PROVIDER
from framework.multi_agent.base_agent import BaseAgent
from framework.rl.budgeted_healing import LOCAL_RULES, repair_batch
from framework.self_healing import ErrorDiagnoser, HealingAgent, assess_repair


def spree_scenarios():
    product = "/products/automatic-espresso-machine"
    link = "page.locator('a[href*=\"/products/\"]').first"
    heading = 'page.get_by_role("heading", level=1).first'
    empty = 'page.get_by_text("Your cart is empty", exact=True).first'
    add_button = 'page.get_by_role("button", name="Add to Cart", exact=False).first'
    definitions = (
        ("catalog", "/products", link, "商品目录应展示商品链接，首个商品链接使用含 /products/ 的 href。", ""),
        ("product_detail", product, heading, "商品详情应展示一级标题。", ""),
        ("empty_cart", "/cart", empty, "空购物车应展示 Your cart is empty。", ""),
        ("add_to_cart", product, add_button, "商品详情可点击 Add to Cart，弹窗随后出现 Checkout 链接。",
         '\n    target.click()\n    page.get_by_role("dialog").get_by_role("link", name="Checkout", exact=True).wait_for(timeout=10000)'),
    )
    for name, route, locator, contract, extra in definitions:
        source = f'''
from urllib.parse import quote

def check(page):
    config = {{"route": {route!r}}}
    page.goto({URL!r} + quote(config["route"]), wait_until="domcontentloaded")
    target = {locator}
    target.wait_for(timeout=10000)
    assert target.is_visible(){extra}
'''
        before_wait = '    target.wait_for(timeout=10000)'
        # A 2 ms wait is forced to fail by temporarily showing a pending state.
        delayed = '''    page.evaluate("""() => {
        const note = document.createElement('div');
        note.id = 'thesis-ready'; note.textContent = 'Ready';
        note.hidden = true; document.body.appendChild(note);
        setTimeout(() => { note.hidden = false; }, 180);
    }""")
    page.locator("#thesis-ready").wait_for(timeout=1000)
'''
        source = source.replace(before_wait, delayed + before_wait, 1)
        faults = dict(FAULTS)
        faults["timeout"] = ('page.locator("#thesis-ready").wait_for(timeout=1000)',
                             'page.locator("#thesis-ready").wait_for(timeout=2)')
        faults["locator"] = (locator, 'page.locator("a")')
        faults["assertion"] = ("assert target.is_visible()", "assert not target.is_visible()")
        faults["data"] = ('config["route"]', 'config["route_missing"]')
        yield Scenario("Spree", name, source, faults, contract)


def check_candidate(browser, candidate, scenario, regression, *, proposal_checked, broken_source=None):
    if candidate is None:
        return {
            "target_passed": False,
            "contract_preserved": False,
            "regression_passed": None,
            "trust": 0.0,
            "spurious": False,
        }
    target = execute(browser, candidate)
    # The local rule may produce invalid syntax or change an unrelated line.
    # Use the same structural verifier as model proposals before accepting it.
    contract_preserved = proposal_checked or equivalent_recipe(candidate, scenario.source)
    independent = execute(browser, regression.source) if target["success"] and contract_preserved else None
    regression_passed = independent["success"] if independent is not None else None
    assessment = assess_repair(
        broken_source if broken_source is not None else scenario.source,
        candidate,
        target_passed=target["success"],
        regression_passed=regression_passed,
    )
    return {
        "target_passed": target["success"],
        "contract_preserved": contract_preserved,
        "regression_passed": regression_passed,
        "trust": assessment.trust,
        "spurious": assessment.spurious,
        "trust_assessment": assessment.to_dict(),
        "target": target,
        "independent_regression": independent,
        "regression_case": regression.name,
    }


def equivalent_recipe(candidate, reference):
    from ast import dump, parse

    try:
        return dump(parse(candidate)) == dump(parse(reference))
    except SyntaxError:
        return False


def collect(browser, scenarios, historical, agent, report, out):
    healer = HealingAgent()
    diagnoser = ErrorDiagnoser()
    by_system = defaultdict(list)
    for scenario in scenarios:
        by_system[scenario.system].append(scenario)
    for scenario in scenarios:
        group = by_system[scenario.system]
        regression = group[(group.index(scenario) + 1) % len(group)]
        clean = execute(browser, scenario.source)
        if not clean["success"]:
            raise RuntimeError(f"Healthy control failed for {scenario.system}/{scenario.name}: {clean['error']}")
        for fault, mutation in scenario.faults.items():
            broken, edit_count = inject_fault(scenario.source, mutation)
            fail = execute(browser, broken)
            if fail["success"]:
                raise RuntimeError(f"Mutation did not fail: {scenario.system}/{scenario.name}/{fault}")
            diagnosis = diagnoser.diagnose({"success": False, "stderr": fail["error"]})
            row = {"system": scenario.system, "scenario": scenario.name, "category": fault,
                   "changed_lines": edit_count, "diagnosis": diagnosis, "source": broken,
                   "fault": fail, "outcomes": {}}
            local_rule = LOCAL_RULES.get(diagnosis["category"])
            if local_rule:
                patch = healer.propose_repair(local_rule, broken, diagnosis)
                if patch is not None and not equivalent_recipe(patch, scenario.source):
                    patch = None
                row["outcomes"][local_rule] = check_candidate(
                    browser, patch, scenario, regression, proposal_checked=False, broken_source=broken
                )
            if scenario.system == "Flask":
                old_llm = historical[(scenario.name, fault)]
                if old_llm["source"] != broken:
                    raise RuntimeError("Historical proposal must match the exact broken script")
                old_outcome = old_llm["outcomes"]["llm_rewrite"]
                passed_guard = old_outcome["verified_patch"] == "accepted"
                model_candidate = scenario.source if passed_guard else None
                detail = {"proposal_status": old_outcome["verified_patch"], "token_usage": old_outcome["usage"],
                          "proposal_source": "2026-11-21 verified API reply"}
            elif agent is not None:
                previous = len(agent.usage)
                response, latency_ms, error = propose(agent, row, scenario.contract, max_edits=edit_count)
                if error and error != "ValueError":
                    raise RuntimeError(f"Live Spree repair API request failed: {error}")
                model_candidate, status = validate_patch(
                    broken, scenario.source, response, fault == "timeout", max_edits=edit_count,
                )
                passed_guard = model_candidate is not None
                detail = {"proposal_status": status, "token_usage": agent.usage[previous:],
                          "proposal_source": "current API reply", "proposal_ms": latency_ms}
            if scenario.system == "Flask" or agent is not None:
                row["outcomes"]["llm_rewrite"] = {
                    **check_candidate(
                        browser, model_candidate, scenario, regression,
                        proposal_checked=passed_guard, broken_source=broken,
                    ),
                    **detail,
                }
            report["matrix"].append(row)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Measured {scenario.system}/{scenario.name}", flush=True)


REPLAY_POLICIES = ("fifo", "greedy", "budgeted_linucb", "transfer")


def replay(rows):
    runs = []
    for budget in (6, 12, 24):
        for seed in range(10):
            order = list(rows)
            random.Random(seed).shuffle(order)
            for policy in REPLAY_POLICIES:
                result = repair_batch(
                    order, lambda event, arm: event["outcomes"][arm], budget, policy=policy
                )
                usage = [
                    record.get("total_tokens")
                    for decision in result["results"]
                    for attempt in decision["attempts"]
                    if attempt["strategy"] == "llm_rewrite"
                    for record in (attempt.get("token_usage") or [{}])
                ]
                result["llm_tokens"] = sum(usage) if all(count is not None for count in usage) else None
                # Keep paired policy outcomes and omit duplicate browser logs.
                result["results"] = [
                    {"system": row["system"], "scenario": row["scenario"], "category": row["category"],
                     "valid_repair": decision["valid_repair"],
                     "strategies": [a["strategy"] for a in decision["attempts"]]}
                    for row, decision in zip(order, result["results"])
                ]
                result["seed"] = seed
                runs.append(result)
    return runs


def summarize_replays(report):
    replay_rows = [row for row in report["matrix"] if "llm_rewrite" in row["outcomes"]]
    report["replay_systems"] = sorted({row["system"] for row in replay_rows})
    report["replay_faults"] = len(replay_rows)
    report["replays"] = replay(replay_rows) if replay_rows else []
    report["summary"] = []
    if not replay_rows:
        return
    for budget in (6, 12, 24):
        for policy in REPLAY_POLICIES:
            runs = [r for r in report["replays"] if r["budget"] == budget and r["policy"] == policy]
            token_counts = [r["llm_tokens"] for r in runs]
            report["summary"].append({
                "budget": budget,
                "policy": policy,
                "mean_valid_repairs": mean(r["valid_repairs"] for r in runs),
                "mean_llm_calls": mean(r["llm_calls"] for r in runs),
                "mean_recorded_llm_tokens": (
                    round(mean(token_counts), 1) if all(count is not None for count in token_counts) else None
                ),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("both", "flask", "spree"), default="both")
    parser.add_argument("--flask-llm", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--measure-spree-llm", action="store_true")
    parser.add_argument("--spree-suite", choices=("pilot", "expanded"), default="expanded")
    parser.add_argument("--plan-only", action="store_true", help="Validate and list fault fixtures without a browser or LLM")
    args = parser.parse_args()
    if args.system != "spree" and args.flask_llm is None and not args.plan_only:
        parser.error("Flask measurements require --flask-llm")
    if args.system == "flask" and args.measure_spree_llm:
        parser.error("--measure-spree-llm requires Spree scenarios")
    if args.measure_spree_llm and not args.plan_only and (not LLM_API_KEY or os.getenv("LLM_MOCK") == "1"):
        parser.error("Spree proposals require a configured live LLM")
    old = json.loads(args.flask_llm.read_text(encoding="utf-8")) if args.system != "spree" and args.flask_llm else {}
    historical = {(row["query"], row["category"]): row for row in old.get("results", [])}
    scenarios = []
    if args.system != "spree":
        flask_faults = {
            **FAULTS,
            "timeout": ('page.locator("#test-ready").wait_for(timeout=1000)',
                        'page.locator("#test-ready").wait_for(timeout=2)'),
            "data": ('quote(sample["query"])', 'quote(sample["query_missing"])'),
        }
        scenarios.extend(Scenario("Flask", query, source_for("http://127.0.0.1:5057", query, expected),
                                  flask_faults) for query, expected in PRODUCTS)
    if args.system != "flask":
        scenarios.extend(spree_scenarios() if args.spree_suite == "pilot" else expanded_spree_scenarios(URL))
    plan = []
    seen_sources = set()
    for scenario in scenarios:
        compile(scenario.source, scenario.name, "exec")
        for category, mutation in scenario.faults.items():
            broken, edit_count = inject_fault(scenario.source, mutation)
            if broken in seen_sources:
                raise ValueError(f"Duplicate fault recipe: {scenario.system}/{scenario.name}/{category}")
            seen_sources.add(broken)
            if category != "syntax":
                compile(broken, scenario.name, "exec")
            plan.append({"system": scenario.system, "scenario": scenario.name,
                         "category": category, "changed_lines": edit_count})
    report = {
        "mode": "fault_fixture_plan" if args.plan_only else "browser_measured_candidates_paired_offline_policy_replay",
        "spree_suite": args.spree_suite if args.system != "flask" else None,
        "planned_faults": len(plan),
        "fault_plan": plan,
        "historical_flask_model": old.get("model"),
        "live_spree_provider": LLM_PROVIDER if args.measure_spree_llm and not args.plan_only else None,
        "live_spree_model": LLM_MODEL if args.measure_spree_llm and not args.plan_only else None,
        "valid_repair": "target_passed AND known_test_contract_preserved AND separate_browser_regression_passed",
        "limits": "Synthetic script faults grouped by functional scenario and tested against known test structure. "
                  "Stale DOM paths change the locator in the test script. "
                  "Flask LLM outcomes reuse preverified proposals. Budgets count calls, not billing.",
        "matrix": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Planned {len(plan)} fault fixtures across {len(scenarios)} scenarios")
        return
    agent = None
    if args.measure_spree_llm:
        agent = BaseAgent("SpreeRepair", "你修复本地 Playwright 功能测试。只返回一个 JSON 对象，保持验证语义。")
        agent.strict_llm = True
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        collect(browser, scenarios, historical, agent, report, args.output)
        browser.close()
    summarize_replays(report)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
