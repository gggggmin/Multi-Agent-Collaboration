"""Verify saved traces, matched fixtures, and preservation of previous versions."""
from collections import Counter
import hashlib
import math
from statistics import mean

from shared import HERE, M, digest, read, save
from local_sharing import load_structured, setup

def verify_revisions():
    jobs = read(HERE / "revision_plan.json")
    counts = Counter()
    for job in jobs:
        record = read(HERE / "revision" / f"{job['id']}.json")
        assert record["job"] == job
        # A batch is restricted to a single issue class and at most two rows.
        missing = sum(row is None for row in job["draft"])
        citations = sum(row is not None and row["requirement_refs"] != [req["name"]]
                        for row, req in zip(job["draft"], job["requirements"], strict=True))
        expectations = sum(row is not None and "积分兑换页" in row["expected"] for row in job["draft"])
        minimum = sum(math.ceil(n/2) for n in (missing, citations, expectations))
        for arm, trace in record["arms"].items():
            counts[arm] += int(trace["rounds"] == minimum)
            assert trace["rounds"] <= 4 and len(trace["history"]) == trace["rounds"] + 1
            assert trace["passed"] == (trace["history"][-1]["remaining"] == 0)
            for entry in trace["history"]:
                kinds = {e["kind"] for e in entry["edits"]}
                assert len(kinds) <= 1 and len(entry["edits"]) <= 2
    return dict(jobs=len(jobs), shortest_rounds=dict(counts))

def status(data):
    return [sum(r["r"]["gate"] and r["r"]["independent"] == "supported" for r in data.values()),
            dict(Counter(r["r"]["independent"] for r in data.values())),
            sum(r["r"]["gate"] and r["r"]["independent"] == "invalid" for r in data.values())]

def verify_scheduling(name, data):
    obj = read(HERE / "scheduling" / (name + ".json"))
    assert len(obj["records"]) == 50
    for budget, summary in obj["budgets"].items():
        for arm, m in summary["means"].items():
            valid = []
            for row in obj["records"]:
                ids = [t["id"] for t in row[arm][:int(budget)]]
                assert len(set(ids)) == int(budget)
                valid.append(sum(data[key]["r"]["gate"] and data[key]["r"]["independent"] == "supported" for key in ids))
            assert mean(valid) == m["valid"]

def verify_carts():
    flat, structured = load_structured()
    bound = {}
    for key, entry in flat.items():
        x = read(HERE / "field_bound_cart" / (key + ".json"))
        assert x["fixture_hash"] == digest(entry["j"])
        assert len(x["result"]["probes"]["heldout"]) == 5
        bound[key] = dict(r=x["result"])
    main = setup()
    for name, data in [("M_main", main), ("M_flat_cart", flat), ("M_mixed", {**main, **flat}),
                       ("N_structured_cart", structured), ("N_mixed", {**main, **structured})]:
        verify_scheduling(name, data)
    return dict(flat=status(flat), structured=status(structured), bound=status(bound))

def verify_history():
    snapshot = read(HERE / "before.json")
    files = [f for f, expected in snapshot.items()
             if not (path := HERE.parent / f).is_file()
             or hashlib.sha256(path.read_bytes()).hexdigest() != expected]
    assert not files, files
    return dict(verified=len(snapshot), changed=files)

def usage():
    counts = {}
    requests = set()
    for folder in (HERE / "calls").iterdir():
        tokens = 0
        n = 0
        for f in folder.glob("*.json"):
            record = read(f)
            assert digest(record["request"]) == f.stem
            assert record["request_id"] not in requests and record["model"] == "deepseek-flash"
            requests.add(record["request_id"])
            tokens += record["usage"]["total_tokens"]
            n += 1
        counts[folder.name] = dict(responses=n, tokens=tokens)
    return counts

if __name__ == "__main__":
    results = dict(revision=verify_revisions(), cart=verify_carts(), history=verify_history(), usage=usage())
    save(HERE / "verification.json", results)
    print(results)
