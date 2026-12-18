"""Compare safe PPO with a shared-gate threshold rule on real LLM trajectories."""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import LLM_API_KEY, LLM_MAX_TOKENS, LLM_MODEL, LLM_PROVIDER, LLM_TEMPERATURE, REQUIREMENTS_DIR
from framework.multi_agent.coordinator import Coordinator
from framework.rag import DocumentParser, Retriever, SemanticChunker
from framework.rl.generation_controller import GenerationController


def run_trial(module, chunks, policy):
    coordinator = Coordinator(
        use_rl=policy.model is not None, generation_controller=policy
    )
    coordinator.creator.strict_llm = True
    coordinator.auditor.strict_llm = True
    started = perf_counter()
    try:
        result = coordinator.run(chunks, module)
    except Exception as exc:
        invalid_response = isinstance(exc, (RuntimeError, ValueError, TypeError, KeyError, AttributeError))
        if not invalid_response and type(exc).__module__.split(".")[0] != "openai":
            raise
        result = {
            "failed": True, "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "history": coordinator.history,
        }
    result["creator_usage"] = coordinator.creator.usage
    result["auditor_usage"] = coordinator.auditor.usage
    result["seconds"] = round(perf_counter() - started, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, type=Path)
    parser.add_argument("--first-safe-stop", action="store_true", help="Let PPO choose revisions only before the shared gate passes")
    parser.add_argument("--baseline", action="append", choices=("threshold", "defects-first"),
                        help="Rule baseline to evaluate; defaults to threshold")
    parser.add_argument("--module", action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--requirements-dir", default=REQUIREMENTS_DIR, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not LLM_API_KEY or os.getenv("LLM_MOCK") == "1":
        parser.error("Set LLM_API_KEY and disable LLM_MOCK for the live experiment")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    chunks = SemanticChunker(DocumentParser()).create_chunks(str(args.requirements_dir))
    if not chunks:
        parser.error("No requirement chunks were parsed")
    retriever = Retriever(ephemeral=True)
    retriever.build_index(chunks)
    modules = args.module or sorted({chunk.module for chunk in chunks})
    requirements = {module: retriever.retrieve_by_module(module) for module in modules}
    if any(not values for values in requirements.values()):
        parser.error("Each selected module needs requirement chunks")

    baselines = args.baseline or ["threshold"]
    policies = {}
    if "threshold" in baselines:
        policies["audit_threshold_rule"] = GenerationController()
    if "defects-first" in baselines:
        policies["defects_first_rule"] = GenerationController(defects_first=True)
    model_policies = {}
    for index, path in enumerate(args.model):
        controller = GenerationController(path, first_safe_stop=args.first_safe_stop)
        name = f"{controller.policy_name}_{index}"
        model_policies[name] = str(path)
        policies[name] = controller
    report = {
        "benchmark": "live_creator_auditor_generation",
        "provider": LLM_PROVIDER, "model": LLM_MODEL,
        "max_tokens_per_call": LLM_MAX_TOKENS, "temperature": LLM_TEMPERATURE,
        "deepseek_thinking": os.getenv("LLM_DEEPSEEK_THINKING"),
        "reference_matching": "normalized_exact_title_or_full_heading",
        "requirements_dir": str(args.requirements_dir),
        "modules": modules, "repeats": args.repeats,
        "policy_checkpoints": model_policies,
        "first_safe_stop": args.first_safe_stop,
        "planned_trials": args.repeats * len(modules) * len(policies),
        "trials": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(args.repeats):
        for module in modules:
            arm_order = list(policies)
            random.Random(f"{repeat}/{module}").shuffle(arm_order)
            for arm in arm_order:
                result = run_trial(module, requirements[module], policies[arm])
                report["trials"].append({"repeat": repeat, "module": module, "arm": arm, **result})
                args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                if result.get("failed"):
                    print(f"Failed live trial {arm}/{module}. Partial results: {args.output}")
                    return 1
    print(f"Saved {len(report['trials'])} live trials to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
