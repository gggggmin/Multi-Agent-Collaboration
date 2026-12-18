"""Exercise the default research pipeline on the local Spree storefront."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_budgeted_browser_healing import spree_scenarios
from run_spree_smoke import STOREFRONT
from framework.multi_agent.pipeline import AgentPipeline
from scripts.verify_project import wait_for_health
from config import SPREE_STOREFRONT_URL
from main import main as run_cli


def validate(output):
    generate = AgentPipeline._run_code_generation
    run = AgentPipeline.run
    generated = output / "generated"
    trace = {}

    def inject_timeout(pipeline, cases):
        page_files, test_files = generate(pipeline, cases)
        catalog = next(scenario for scenario in spree_scenarios() if scenario.name == "catalog")
        before, after = catalog.faults["timeout"]
        source = catalog.source.replace(before, after, 1)
        fault = generated / "test_injected_spree_timeout.py"
        fault.write_text(source + "\n\ndef test_injected_spree_timeout(page):\n    check(page)\n", encoding="utf-8")
        return page_files, [*test_files, str(fault)]

    def capture_trace(pipeline):
        result = run(pipeline)
        trace.update(result)
        return result

    cli = [
        "main.py", "pipeline", "--output", str(generated),
        "--regression", f"{generated / 'test_cart.py'}::test_show_empty_cart",
    ]
    with (
        patch.object(sys, "argv", cli),
        patch.object(AgentPipeline, "_run_code_generation", inject_timeout),
        patch.object(AgentPipeline, "run", capture_trace),
    ):
        run_cli()
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with patch.dict("os.environ", {
        "LLM_MOCK": "1",
        "NEXT_TELEMETRY_DISABLED": "1",
        "SPREE_API_URL": "http://127.0.0.1:3000",
    }):
        with (output / "next.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                ["node", "node_modules/next/dist/bin/next", "dev", "--hostname", "127.0.0.1", "--port", "3001"],
                cwd=STOREFRONT, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                wait_for_health(f"{SPREE_STOREFRONT_URL}/products", timeout=90)
                trace = validate(output)
            finally:
                server.terminate()
                server.wait(timeout=10)
    report = {
        "generation_source": "mock_ground_truth_and_spree_requirement_documents",
        "injected_fault": "Spree catalog timeout",
        "trace": trace,
    }
    (output / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    execution = trace["execution"]
    repairs = trace["healing"]
    healthy = [row for row in execution if Path(row["script"]).stem != "test_injected_spree_timeout"]
    fault = [row for row in execution if Path(row["script"]).stem == "test_injected_spree_timeout"]
    verified = (
        trace["target"] == "spree"
        and trace["generation_policy"] == "revision_ppo"
        and trace["healing_policy"] == "linucb"
        and len(healthy) == 3 and all(row["success"] for row in healthy)
        and len(fault) == 1 and not fault[0]["success"]
        and len(repairs) == 1 and repairs[0]["success"]
        and repairs[0]["verification"]["regression_passed"]
    )
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
