"""Compare one live revision per arm from shared Spree Creator–Auditor starts."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LLM_API_KEY, LLM_MODEL, LLM_PROVIDER, SPREE_REQUIREMENTS_DIR
from framework.multi_agent.coordinator import Coordinator
from framework.rag import DocumentParser
from framework.rl.generation_controller import GenerationController


def requirement_chunks(module):
    path = SPREE_REQUIREMENTS_DIR / f"{module}_requirements.md"
    return [{"content": chunk.content, "metadata": chunk.to_dict()}
            for chunk in DocumentParser().parse_markdown(str(path))]


def state_key(module, row):
    return json.dumps([module, row["cases"], row["audit_result"]], sort_keys=True, ensure_ascii=False)


def decide_actions(row, policies):
    return {name: policy.decide_state(
        row["generation_decision"]["state"], audit_passed=bool(row["audit_result"]["passed"]),
    )["action"] for name, policy in policies.items()}


def find_starts(logs, policies, modules, *, disagreements_only):
    seen_trials = set()
    seen_starts = set()
    for path in logs:
        data = json.loads(path.read_text(encoding="utf-8"))
        for trial_index, trial in enumerate(data["trials"]):
            module = trial["module"]
            history = trial["history"]
            if module not in modules or not history:
                continue
            trial_key = state_key(module, history[0])
            if trial_key in seen_trials:
                continue
            seen_trials.add(trial_key)
            for row in history:
                recorded = row["generation_decision"]
                if recorded["gate_allows_accept"]:
                    continue
                if row["iteration"] >= min(policy.env.max_iterations for policy in policies.values()):
                    continue
                actions = decide_actions(row, policies)
                key = state_key(module, row)
                if key in seen_starts or (disagreements_only and len(set(actions.values())) == 1):
                    continue
                seen_starts.add(key)
                yield module, {"source": str(path), "source_trial": trial_index,
                               "source_arm": trial["arm"], "repeat": trial.get("repeat")}, row
                break


def live_coordinator():
    coordinator = Coordinator(use_rl=False)
    coordinator.creator.strict_llm = True
    coordinator.auditor.strict_llm = True
    return coordinator


def capture_start(module, chunks, baseline):
    coordinator = live_coordinator()
    cases = coordinator.creator.generate(chunks, module)
    audit = coordinator.auditor.audit(cases, chunks)
    return {"cases": cases, "audit_result": audit, "iteration": 1,
            "generation_decision": baseline.decide(cases, chunks, audit, 1, 0.0),
            "creator_usage": coordinator.creator.usage, "auditor_usage": coordinator.auditor.usage}


def revise(module, chunks, row, action, controller):
    coordinator = live_coordinator()
    old_state = row["generation_decision"]["state"]
    try:
        cases = coordinator._regenerate(row["cases"], chunks, row["audit_result"]["issues"], revision=action)
        audit = coordinator.auditor.audit(cases, chunks)
        decision = controller.decide(cases, chunks, audit, row["iteration"] + 1, old_state["coverage"])
        result = {"cases": cases, "audit": audit, "decision": decision}
    except (ValueError, RuntimeError, TypeError, KeyError, AttributeError) as exc:
        result = {"failed": True, "error_type": type(exc).__name__}
    result.update({
        "module": module,
        "revision_action": action,
        "creator_usage": coordinator.creator.usage,
        "auditor_usage": coordinator.auditor.usage,
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--logs", nargs="+", type=Path)
    source.add_argument("--fresh", action="store_true", help="Capture new shared initial generation and audit records")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--module", action="append", choices=("account", "cart", "checkout", "product", "search"))
    parser.add_argument("--repeats", type=int, default=8, help="Fresh initial attempts per module")
    parser.add_argument("--disagreements-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="List attempts or archived starts without live calls")
    args = parser.parse_args()
    if not args.plan_only and (not LLM_API_KEY or os.getenv("LLM_MOCK") == "1"):
        parser.error("A configured live model is required")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not args.checkpoint.is_file():
        parser.error("--checkpoint must be an existing model file")
    modules = list(dict.fromkeys(args.module or ("account", "cart", "checkout", "product", "search")))
    chunks = {module: requirement_chunks(module) for module in modules}
    if any(not values for values in chunks.values()):
        parser.error("Each module must have parsed requirements")
    attempts = [{"module": module, "repeat": repeat} for repeat in range(1, args.repeats + 1)
                for module in modules] if args.fresh else []

    policies = {
        "defects_first_rule": GenerationController(first_safe_stop=True, defects_first=True),
        "revision_ppo": GenerationController(args.checkpoint, first_safe_stop=True),
    }
    report = {
        "mode": "matched_revision_plan" if args.plan_only else "matched_single_live_revision",
        "provider": LLM_PROVIDER if not args.plan_only else None,
        "model": LLM_MODEL if not args.plan_only else None, "checkpoint": str(args.checkpoint),
        "modules": modules, "disagreements_only": args.disagreements_only,
        "selection": "Fresh initial blocked audits or the first eligible blocked round per distinct archived trajectory.",
        "limitations": "One proposed revision and audit per branch. Attempts within a module share its requirements.",
        "planned_start_attempts": attempts,
        "maximum_initial_calls": 2 * len(attempts),
        "maximum_revision_calls": 4 * len(attempts) if args.fresh else None,
        "screened_fresh_starts": [],
        "starts": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def run_pair(module, provenance, row, actions):
        sample_id = f"{module}-{len(report['starts']) + 1:03d}"
        entry = {
            **provenance, "module": module, "round": row["iteration"],
            "start_state": row["generation_decision"]["state"],
            "start_cases": row["cases"], "start_audit": row["audit_result"],
            "actions": actions, "branches": {},
        }
        report["starts"][sample_id] = entry
        save()
        if args.plan_only:
            return
        ordering = list(policies)
        random.Random(sample_id).shuffle(ordering)
        for name in ordering:
            entry["branches"][name] = revise(module, chunks[module], row, actions[name], policies[name])
            save()
            print(f"{sample_id} {name}: {actions[name]}", flush=True)

    if args.logs:
        for module, provenance, row in find_starts(args.logs, policies, modules,
                                                   disagreements_only=args.disagreements_only):
            run_pair(module, provenance, row, decide_actions(row, policies))
    elif not args.plan_only:
        seen = set()
        for attempt in attempts:
            module = attempt["module"]
            row = capture_start(module, chunks[module], policies["defects_first_rule"])
            key = state_key(module, row)
            actions = decide_actions(row, policies)
            report["screened_fresh_starts"].append({**attempt, **row, "actions": actions,
                                                   "duplicate": key in seen})
            save()
            eligible = not row["generation_decision"]["gate_allows_accept"] and key not in seen
            seen.add(key)
            if eligible and (not args.disagreements_only or len(set(actions.values())) > 1):
                run_pair(module, {"source": "fresh", "repeat": attempt["repeat"]}, row, actions)
    save()
    print(f"Planned {len(attempts)} fresh attempts, selected {len(report['starts'])} pairs", flush=True)
    return 0 if args.plan_only or report["starts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
