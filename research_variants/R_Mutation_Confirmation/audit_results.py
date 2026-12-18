"""Verify archived scores, and replay the lower-cost one-call baseline."""
from collections import defaultdict
from capture_trials import HERE, read, save
from methods import LIMIT, evaluate, matrix, normalize


def main():
    observations = [read(p) for p in sorted((HERE / "observations").glob("*.json"))]
    outcomes = [read(p) for p in sorted((HERE / "rows").glob("*.json"))]
    assert len(outcomes) == 24
    proposed = {r["request_id"]: r for r in (read(path) for path in (HERE / "calls" / "propose").glob("*.json"))}
    raw = {row["job"]["id"]: row for row in observations}
    one_call, stats = [], defaultdict(int)
    for outcome in outcomes:
        key, family = outcome["job"]["id"], outcome["job"]["family"]
        observed = raw[key]
        assert not observed["mismatches"]
        for arm in outcome["arms"].values():
            checks = arm["checks"]
            assert len(checks) <= LIMIT
            for field, value in evaluate(checks, observed, False).items():
                assert arm[field] == value
        direct_id = outcome["arms"]["model_rank"]["calls"][0]["id"]
        record = proposed[direct_id]
        dev = [row for row in observations if row["job"]["family"] == family and
               row["job"]["split"] == "development"]
        pool, _ = matrix(normalize(record["result"], family), dev)
        result = evaluate(pool[:LIMIT], observed, False)
        one_call.append(dict(id=key, checks=pool[:LIMIT], request_id=record["request_id"], **result))
        stats["clean"] += result["clean"]
        stats["killed"] += len(result["detected"])
        stats["faults"] += len(result["mutants"])
        stats["tokens"] += record["usage"]["total_tokens"]

        ppo, audit = (outcome["arms"][name] for name in ("safe_bc_ppo", "audit_rule"))
        sequences = [[entry["decision"]["action"] for entry in r["revision"]["history"][:-1]]
                     for r in (ppo, audit)]
        stats["ppo_rule_actions_differ"] += sequences[0] != sequences[1]
        stats["ppo_rule_outputs_differ"] += ppo["checks"] != audit["checks"]
        stats["ppo_rule_detection_differs"] += ppo["detected"] != audit["detected"]
    save(HERE / "audit_results.json", dict(stats=stats, one_call_rows=one_call))
    print(dict(stats))


if __name__ == "__main__":
    main()
