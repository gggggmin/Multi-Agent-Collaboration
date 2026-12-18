"""Check held-out results and attribute detections to new candidate fields."""
from collections import Counter, defaultdict
import hashlib

from collect_u import BENIGN, HOLDOUT, HERE, prior
from run_u import accept, evaluate


def verify():
    frozen = prior.read(HERE / "frozen_parameters.json")
    assert frozen["protocol_sha256"] == hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
    assert frozen["script_sha256"] == hashlib.sha256((HERE / "run_u.py").read_bytes()).hexdigest()
    raw_results = prior.read(HERE / "pair_results.json")
    raw_summary = prior.read(HERE / "summary.json")
    items = {}
    misses = []
    for job in prior.read(HERE / "plan.json"):
        if job["split"] == "holdout":
            key = job["id"]
            row = prior.read(HERE / "observations" / f"{key}.json")
            assert set(row["faults"]) == set(HOLDOUT[job["family"]])
            assert set(row["benign"]) <= set(BENIGN[job["family"]])
            misses.extend([key, mechanism] for mechanism in BENIGN[job["family"]] if mechanism not in row["benign"])
            items[key] = row
    results = {}
    for budget, scores in raw_results.items():
        assert set(scores) == set(items)
        counts = defaultdict(Counter)
        group = defaultdict(lambda: defaultdict(Counter))
        for key, measures in scores.items():
            case = items[key]
            initial = prior.read(HERE / "candidates" / f"{key}.json")["initial"]
            initial_fields = {rule[0] for rule in initial}
            for method, scored in measures.items():
                recalculated = evaluate(scored["rules"], case)
                assert recalculated == {k: v for k, v in scored.items() if k != "rules"}
                count = counts[method]
                family = group[method][case["job"]["family"]]
                count["killed"] += scored["killed"]
                family["killed"] += scored["killed"]
                family["total"] += scored["total"]
                family["benign"] += scored["benign_pass"]
                family["benign_total"] += scored["benign_total"]
                if scored["benign_pass"] == scored["benign_total"]:
                    count["kills_with_all_benign_pass"] += scored["killed"]
                novel = [rule for rule in scored["rules"] if rule[0] not in initial_fields]
                if method in ("generic", "feedback"):
                    count["selected_novel_fields"] += len(novel)
                    for name in scored["detected"]:
                        mutant = case["faults"][name]
                        if initial and accept(initial, mutant) and novel and not accept(novel, mutant):
                            count["kills_missing_in_full_initial_pool"] += 1
        assert all(v["killed"] == raw_summary["budgets"][budget][method]["killed"] for method, v in counts.items())
        results[budget] = {"methods": counts, "families": group}
    calls = [prior.read(path) for path in (HERE / "calls").glob("*/*.json")]
    prior.save(HERE / "verification.json", dict(
        comparisons=results, absent_benign_cases=misses,
        unique_responses=len({row["request_id"] for row in calls}),
        actual_tokens=sum(row["usage"]["total_tokens"] for row in calls)))
    print("Validated", len(items), "held-out trajectories and", len(results), "budgets")
    for method, counts in results["all"]["methods"].items():
        print(method, dict(counts))


if __name__ == "__main__":
    verify()
