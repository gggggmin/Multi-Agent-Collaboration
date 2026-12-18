"""Compare frozen revision choices on recorded Spree Creator–Auditor states."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.rl.generation_controller import GenerationController


def replay(logs, checkpoints):
    controllers = {
        "threshold_rule": GenerationController(first_safe_stop=True),
        "defects_first_rule": GenerationController(first_safe_stop=True, defects_first=True),
    }
    controllers.update({
        path.stem: GenerationController(path, first_safe_stop=True)
        for path in checkpoints
    })
    rounds = []
    trials = []
    for log in logs:
        data = json.loads(log.read_text(encoding="utf-8"))
        for trial in data["trials"]:
            prefix = dict.fromkeys(controllers)
            count_before = len(rounds)
            for row in trial["history"]:
                recorded = row["generation_decision"]
                actions = {
                    name: controller.decide_state(
                        recorded["state"], audit_passed=bool(row["audit_result"]["passed"]),
                    )["action"]
                    for name, controller in controllers.items()
                }
                for name, action in actions.items():
                    if prefix[name] is None and action != recorded["action"]:
                        prefix[name] = row["iteration"]
                rounds.append({
                    "module": trial["module"],
                    "recorded_policy": trial["arm"],
                    "iteration": row["iteration"],
                    "gate_allows_accept": recorded["gate_allows_accept"],
                    "observed_action": recorded["action"],
                    "replayed_actions": actions,
                })
            trials.append({
                "source": str(log),
                "module": trial["module"],
                "recorded_policy": trial["arm"],
                "round_count": len(rounds) - count_before,
                "first_action_differing_from_recorded": prefix,
            })

    return {
        "benchmark": "offline_decision_replay_from_recorded_spree_model_runs",
        "limitations": [
            "Actions replay on observed features. Future states and costs after a new action are unknown.",
            "Rounds from the same trajectory are dependent. No new LLM calls are made.",
        ],
        "checkpoints": [str(path) for path in checkpoints],
        "trajectory_count": len(trials),
        "round_count": len(rounds),
        "gate_pass_rounds": sum(r["gate_allows_accept"] for r in rounds),
        "actions": {
            name: dict(Counter(r["replayed_actions"][name] for r in rounds))
            for name in controllers
        },
        "difference_from_defects_first": {
            name: sum(r["replayed_actions"][name] != r["replayed_actions"]["defects_first_rule"] for r in rounds)
            for name in controllers
        },
        "trials": trials,
        "rounds": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", required=True, type=Path)
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = replay(args.logs, args.checkpoints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{report['trajectory_count']} trajectories, {report['round_count']} recorded rounds")
    print(report["difference_from_defects_first"])


if __name__ == "__main__":
    main()
