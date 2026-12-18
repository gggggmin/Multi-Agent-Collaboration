"""Evaluate live LLM one-line repair proposals on local functional tests."""

import argparse
import ast
import json
import os
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright

from run_browser_healing_benchmark import PRODUCTS, compare, execute, source_for
from config import LLM_API_KEY, LLM_MAX_TOKENS, LLM_MODEL, LLM_PROVIDER
from framework.multi_agent.base_agent import BaseAgent


def validate_patch(broken, healthy, proposal, allow_timeout_variation=False, *, max_edits=1):
    """Allow only patches matching the known-good test semantics."""
    fence = chr(96) * 3
    try:
        patch = json.loads(proposal.strip().removeprefix(fence + "json").removesuffix(fence).strip())
        edits = [patch] if max_edits == 1 else patch["edits"]
        if not isinstance(edits, list) or not 1 <= len(edits) <= max_edits:
            return None, "invalid_patch"
        lines = broken.splitlines()
        edited = set()
        for edit in edits:
            number, replacement = edit["line"], edit["replacement"]
            if (type(number) is not int or not 1 <= number <= len(lines) or number in edited
                    or not isinstance(replacement, str) or "\n" in replacement or "\r" in replacement):
                return None, "invalid_patch"
            edited.add(number)
            lines[number - 1] = replacement
        patched_tree = ast.parse("\n".join(lines))
        expected_tree = ast.parse(healthy)
    except (KeyError, TypeError, ValueError, SyntaxError):
        return None, "invalid_patch"

    if allow_timeout_variation:
        for node in ast.walk(patched_tree):
            if not isinstance(node, ast.keyword) or node.arg != "timeout":
                continue
            value = node.value
            if isinstance(value, ast.Constant) and type(value.value) is int and 500 <= value.value <= 5000:
                value.value = 1000
    if ast.dump(patched_tree) != ast.dump(expected_tree):
        return None, "changes_test_contract"
    # Execute the locally generated test after checking equivalent syntax.
    return healthy, "accepted"


def propose(agent, row, contract=None, *, max_edits=1):
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(row["source"].splitlines(), 1))
    if contract is None:
        contract = ("搜索按钮可通过 role=button 和名称“搜索”定位。输入关键词并提交后，"
                    "对应的产品名称必须可见。等待页面准备信号需使用足够的显式超时。")
    if max_edits == 1:
        format_request = ('请返回 JSON 对象，如 {"line": 4, "replacement": "    example()"}。\n'
                          '只替换一行，replacement 保留缩进，行号从 1 开始。')
    else:
        format_request = ('请返回 JSON 对象，如 {"edits": [{"line": 4, "replacement": "    example()"}]}。'
                          f'最多替换 {max_edits} 行，每行只出现一次。replacement 保留缩进，行号从 1 开始。')
    prompt = f"""修复以下本地电商功能测试，保持场景和业务断言。
业务约束：{contract}
{format_request}

原始错误：{row["fault"]["error"]}
测试脚本：
{numbered}"""
    started = perf_counter()
    try:
        response = agent.chat([{"role": "user", "content": prompt}])
    except Exception as exc:
        if not isinstance(exc, ValueError) and type(exc).__module__.split(".")[0] != "openai":
            raise
        return "", round((perf_counter() - started) * 1000, 3), type(exc).__name__
    return response, round((perf_counter() - started) * 1000, 3), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-products", type=int, choices=range(1, len(PRODUCTS) + 1), default=len(PRODUCTS))
    args = parser.parse_args()
    if not LLM_API_KEY or os.getenv("LLM_MOCK") == "1":
        parser.error("A configured live LLM is required")
    measured = json.loads(args.matrix.read_text(encoding="utf-8"))
    products = dict(PRODUCTS[:args.max_products])
    rows = [row for row in measured["faults"] if row["query"] in products]
    if not rows:
        parser.error("The matrix has no matching test scenarios")
    agent = BaseAgent("LiveRepair", "你修复本地 Playwright 功能测试。只返回一个 JSON 对象，保持验证语义。")
    agent.strict_llm = True
    report = {
        "benchmark": "live_llm_one_line_repair_and_paired_policy_replay",
        "provider": LLM_PROVIDER, "model": LLM_MODEL, "max_tokens_per_call": LLM_MAX_TOKENS,
        "matrix": str(args.matrix), "planned_faults": len(rows),
        "limits": "One local Flask search fixture family, one request per fault. Verify proposals against a known-good test.",
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        for row in rows:
            healthy = source_for(measured["base_url"], row["query"], products[row["query"]])
            if not execute(browser, healthy)["success"]:
                raise RuntimeError(f"Healthy browser control failed for {row['query']}")
            usage_before = len(agent.usage)
            response, latency, error = propose(agent, row)
            if error:
                candidate, status = None, "request_failed"
            else:
                candidate, status = validate_patch(
                    row["source"], healthy, response, row["category"] == "timeout"
                )
            verification = execute(browser, candidate) if candidate else None
            row["outcomes"]["llm_rewrite"] = {
                "success": bool(verification and verification["success"]),
                "verified_patch": status, "proposal_ms": latency,
                "usage": agent.usage[usage_before:], "api_error": error,
                "verification": verification,
            }
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            if error and error != "ValueError":
                print(f"LLM request failed ({error}). Saved partial results.")
                return 1
        browser.close()
    report["replays"], report["aggregate"] = compare(rows, 10, include_llm=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
