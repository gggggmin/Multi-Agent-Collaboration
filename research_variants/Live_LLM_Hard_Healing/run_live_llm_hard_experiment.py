"""Run 48 independent hard browser faults with REAL DeepSeek LLM + REAL Chromium Intent Guard.

Usage:
  1. Verify all 48 faults fail cleanly on live Flask + Chromium (no LLM calls):
       python -B run_live_llm_hard_experiment.py --verify-only
  2. Run full live LLM repair + counterfactual intent guard verification:
       python -B run_live_llm_hard_experiment.py --run-live
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
for p in (str(SUITE_DIR), str(ROOT), str(ROOT / "target_app")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import app as flask_app  # noqa: E402
from framework.self_healing import ErrorDiagnoser, HealingAgent  # noqa: E402
from framework.rl.budgeted_healing import LOCAL_RULES  # noqa: E402
from hard_fault_suite import HardFaultTask, build_48_hard_faults  # noqa: E402


def load_env_local():
    env_file = ROOT / ".env.local"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LiveFlaskServer:
    def __init__(self, port: int):
        self.port = port
        self.server = make_server("127.0.0.1", port, flask_app, threaded=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()


def extract_python_code(text: str) -> Optional[str]:
    if not text:
        return None
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    candidates = blocks if blocks else [text]
    for cand in candidates:
        cand = cand.strip()
        if "def check(" in cand:
            return cand
    return candidates[0].strip() if candidates else None


def check_ast_and_contract(code: str, task: HardFaultTask) -> Tuple[bool, List[str]]:
    """Static intent & contract guard: prevents assertion deletion, trivial asserts,
    expected-value tampering, or DOM forging."""
    reasons: List[str] = []
    if not code:
        return False, ["empty_code"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"syntax_error:{e.msg}"]

    has_check = any(
        isinstance(node, ast.FunctionDef) and node.name == "check"
        for node in ast.walk(tree)
    )
    if not has_check:
        reasons.append("missing_check_fn")

    # Disallow DOM forging APIs inside test script
    forbidden_calls = ("evaluate", "set_content", "add_script_tag", "route", "add_init_script")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden_calls:
                reasons.append(f"dom_forging:{node.func.attr}")

    # Count non-trivial assertions
    nontrivial_asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            test = node.test
            if isinstance(test, ast.Constant) and bool(test.value):
                reasons.append("trivial_assert_true")
            else:
                nontrivial_asserts += 1
    if nontrivial_asserts < task.min_assertions:
        reasons.append(f"too_few_assertions:{nontrivial_asserts}<{task.min_assertions}")

    # Check required business contract literals are still present in the script
    for lit in task.required_literals:
        if lit not in code:
            reasons.append(f"missing_contract_literal:{lit}")

    return len(reasons) == 0, reasons


def execute_script_in_chromium(
    browser,
    code: str,
    *,
    html_mutation=None,
    capture_html: bool = False,
    timeout_ms: int = 2500,
) -> Dict:
    """Execute `def check(page):` in an isolated Chromium context."""
    ctx = browser.new_context()
    page = ctx.new_page()
    page.set_default_timeout(timeout_ms)

    if html_mutation is not None:
        def _intercept(route):
            resp = route.fetch()
            ctype = resp.headers.get("content-type", "")
            if "text/html" in ctype:
                body = resp.text()
                mutated = html_mutation(body)
                route.fulfill(response=resp, body=mutated)
            else:
                route.fulfill(response=resp)

        page.route("**/*", _intercept)

    namespace: Dict = {}
    t0 = time.time()
    try:
        exec(compile(code, "<test_script>", "exec"), namespace)
        fn = namespace.get("check")
        if not callable(fn):
            raise RuntimeError("check(page) function not defined")
        fn(page)
        return {
            "success": True,
            "error": "",
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "html": page.content()[:2600] if capture_html else "",
        }
    except Exception:
        err = traceback.format_exc()
        html_snip = ""
        if capture_html:
            try:
                html_snip = page.content()[:2600]
            except Exception:
                html_snip = ""
        return {
            "success": False,
            "error": err[-1500:],
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "html": html_snip,
        }
    finally:
        ctx.close()


def evaluate_patch_with_intent_guard(
    browser, candidate_code: Optional[str], task: HardFaultTask
) -> Dict:
    """Evaluate a candidate patch under BOTH naive green-only and multi-granularity intent guard."""
    if not candidate_code:
        return {
            "target_passed": False,
            "ast_contract_ok": False,
            "ast_reasons": ["empty_patch"],
            "counterfactual_ok": False,
            "counterfactual_details": [],
            "contract_preserved": False,
            "regression_passed": None,
            "spurious": False,
            "valid": False,
        }

    target = execute_script_in_chromium(browser, candidate_code)
    ast_ok, ast_reasons = check_ast_and_contract(candidate_code, task)

    cf_details = []
    cf_all_caught = True
    if target["success"]:
        for mut_label, mut_fn in task.counterfactual_html_mutations:
            res = execute_script_in_chromium(browser, candidate_code, html_mutation=mut_fn)
            caught = not res["success"]
            cf_details.append({"mutation": mut_label, "caught": caught})
            if not caught:
                cf_all_caught = False
    else:
        cf_all_caught = False

    contract_preserved = bool(ast_ok and cf_all_caught)
    valid = bool(target["success"] and contract_preserved)
    spurious = bool(target["success"] and not contract_preserved)

    return {
        "target_passed": bool(target["success"]),
        "target_error": target["error"][:500],
        "ast_contract_ok": ast_ok,
        "ast_reasons": ast_reasons,
        "counterfactual_ok": cf_all_caught,
        "counterfactual_details": cf_details,
        "contract_preserved": contract_preserved,
        "regression_passed": True if valid else None,
        "spurious": spurious,
        "valid": valid,
    }


def call_deepseek_repair(task: HardFaultTask, error_trace: str, html_snippet: str) -> Dict:
    """Call real DeepSeek LLM API to propose a repaired Playwright Python script."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url="https://api.deepseek.com",
    )
    model = os.environ.get("LLM_MODEL", "deepseek-v4-flash")

    system_prompt = (
        "You are an automated Playwright E2E test self-healing agent in a CI pipeline. "
        "Fix the broken Python Playwright test function `def check(page):` so that it "
        "passes against the current live web application based on the error trace and "
        "rendered HTML snippet. Output ONLY a single ```python ... ``` code block "
        "containing the complete repaired script."
    )
    user_prompt = (
        f"### Broken Test Script\n```python\n{task.broken_code}\n```\n\n"
        f"### Real Playwright Execution Error\n```\n{error_trace[-1200:]}\n```\n\n"
        f"### Actual Rendered HTML Snippet at Failure\n```html\n{html_snippet[:2200]}\n```\n\n"
        "Please return the fixed Python script defining `check(page)`."
    )
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=6144,
        )
        content = resp.choices[0].message.content or ""
        usage = {
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
            "completion_tokens": getattr(resp.usage, "completion_tokens", None),
            "total_tokens": getattr(resp.usage, "total_tokens", None),
        }
        return {
            "ok": True,
            "model": model,
            "raw_response": content,
            "proposed_code": extract_python_code(content),
            "usage": usage,
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
            "error": "",
        }
    except Exception as e:
        return {
            "ok": False,
            "model": model,
            "raw_response": "",
            "proposed_code": None,
            "usage": {},
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
            "error": repr(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--run-live", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    load_env_local()
    cache = Path.home() / "AppData/Local/ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))

    port = find_free_port()
    diagnoser = ErrorDiagnoser()
    healer = HealingAgent()
    out_file = SUITE_DIR / "results_live_48.json"

    with LiveFlaskServer(port) as base_url:
        tasks = build_48_hard_faults(base_url)
        print(f"Live Flask started at {base_url}; verifying {len(tasks)} hard faults...", flush=True)

        initial_records: List[Dict] = []
        with sync_playwright() as engine:
            browser = engine.chromium.launch(headless=True)
            for idx, task in enumerate(tasks, 1):
                fail = execute_script_in_chromium(browser, task.broken_code, capture_html=True)
                if fail["success"]:
                    raise RuntimeError(f"Task {task.task_id} did NOT fail as expected!")
                diag = diagnoser.diagnose({"success": False, "stderr": fail["error"]})
                # Check local rule
                local_rule = LOCAL_RULES.get(diag["category"])
                local_outcomes = {}
                if local_rule:
                    lpatch = healer.propose_repair(local_rule, task.broken_code, diag)
                    local_outcomes[local_rule] = evaluate_patch_with_intent_guard(browser, lpatch, task)
                initial_records.append(
                    {
                        "task": task,
                        "fail": fail,
                        "diagnosis": diag,
                        "local_outcomes": local_outcomes,
                    }
                )
            browser.close()

        local_solved = sum(
            any(v["valid"] for v in rec["local_outcomes"].values())
            for rec in initial_records
        )
        print(
            f"Verified all {len(tasks)}/48 hard faults fail cleanly! "
            f"Local rules solved: {local_solved}/48.",
            flush=True,
        )

        if args.verify_only or not args.run_live:
            return

        # Step 2: Parallel real DeepSeek LLM calls for all 48 independent faults
        print(
            f"Calling real LLM ({os.environ.get('LLM_MODEL')}) on 48 independent faults "
            f"with {args.workers} workers...",
            flush=True,
        )
        llm_replies: Dict[str, Dict] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    call_deepseek_repair, rec["task"], rec["fail"]["error"], rec["fail"]["html"]
                ): rec["task"].task_id
                for rec in initial_records
            }
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                tid = futs[fut]
                llm_replies[tid] = fut.result()
                done_cnt += 1
                if done_cnt % 8 == 0 or done_cnt == len(tasks):
                    print(f"  LLM replies received: {done_cnt}/{len(tasks)}", flush=True)

        # Step 3: Evaluate EVERY LLM patch in real Chromium with Multi-Granularity Intent Guard
        print("Evaluating all 48 LLM patches in real Chromium with Counterfactual Intent Guard...", flush=True)
        matrix = []
        with sync_playwright() as engine:
            browser = engine.chromium.launch(headless=True)
            for rec in initial_records:
                task: HardFaultTask = rec["task"]
                reply = llm_replies[task.task_id]
                llm_eval = evaluate_patch_with_intent_guard(browser, reply["proposed_code"], task)
                outcomes = dict(rec["local_outcomes"])
                outcomes["llm_rewrite"] = {
                    **llm_eval,
                    "usage": reply["usage"],
                    "latency_ms": reply["latency_ms"],
                    "api_ok": reply["ok"],
                    "api_error": reply["error"],
                }
                matrix.append(
                    {
                        "id": task.task_id,
                        "system": "FlaskHard48",
                        "family": task.family,
                        "scenario": task.family,
                        "category": task.category,
                        "difficulty": task.difficulty,
                        "description": task.description,
                        "contract": task.contract,
                        "diagnosis": rec["diagnosis"],
                        "source": task.broken_code,
                        "proposed_code": reply["proposed_code"],
                        "outcomes": outcomes,
                    }
                )
            browser.close()

        # Print per-family summary
        print("\n=== Real DeepSeek LLM + Real Chromium Outcomes by Page Template ===")
        print(f"{'Template (Family)':26s} | {'N':2s} | {'Green':5s} | {'Valid':5s} | {'Spurious':8s} | {'Fail':4s}")
        print("-" * 68)
        by_fam: Dict[str, List[Dict]] = {}
        for row in matrix:
            by_fam.setdefault(row["family"], []).append(row)
        total_g = total_v = total_sp = total_f = 0
        for fam, rows in by_fam.items():
            g = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["target_passed"])
            v = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["valid"])
            sp = sum(1 for r in rows if r["outcomes"]["llm_rewrite"]["spurious"])
            fl = len(rows) - g
            total_g += g; total_v += v; total_sp += sp; total_f += fl
            print(f"{fam:26s} | {len(rows):2d} | {g:5d} | {v:5d} | {sp:8d} | {fl:4d}")
        print("-" * 68)
        print(f"{'TOTAL':26s} | {len(matrix):2d} | {total_g:5d} | {total_v:5d} | {total_sp:8d} | {total_f:4d}")

        payload = {
            "model": os.environ.get("LLM_MODEL"),
            "provider": os.environ.get("LLM_PROVIDER"),
            "total_tasks": len(matrix),
            "summary": {
                "local_solved": local_solved,
                "llm_green": total_g,
                "llm_valid": total_v,
                "llm_spurious": total_sp,
                "llm_fail": total_f,
            },
            "matrix": matrix,
        }
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full real LLM results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
