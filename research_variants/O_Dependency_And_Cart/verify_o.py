"""Verify provenance, paired outcomes, and the historical version snapshot."""
from collections import Counter
from pathlib import Path
import hashlib

from paths_o import HERE, N, digest, read, save

def verify_archive():
    snapshot = read(HERE / "before.json")
    changes = []
    for file, expected in snapshot.items():
        path = HERE.parent / file
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changes.append(file)
    assert not changes, changes
    return dict(files=len(snapshot), changed=changes)

def evidence():
    records = {}
    total_tokens = 0
    for file in (HERE / "calls").glob("*/*.json"):
        call = read(file)
        assert file.stem == digest(call["request"])
        assert call["request_id"] not in records
        records[call["request_id"]] = call
        total_tokens += call["usage"]["total_tokens"]
    data = read(HERE / "evidence_results.json")
    assert len(data) == 10
    for item in data:
        assert all(arm["request_id"] in records
                   and (arm["audit_id"] is None or arm["audit_id"] in records)
                   for arm in item["arms"].values())
    return dict(calls=len(records), tokens=total_tokens,
                outcomes={a:dict(Counter(v["arms"][a]["result"] for v in data)) for a in ("stale","truth")})

def browser():
    plan = read(HERE / "fresh_cart_plan.json")
    results = [read(HERE / "fresh_cart" / (p["id"] + ".json")) for p in plan]
    groups = {frozenset(p["slug"] for p in j["products"]) for j in plan}
    assert len(groups) == len(results) == 12
    misses = []
    for job, row in zip(plan, results, strict=True):
        assert row["job"] == job
        checks = row["probes"]
        assert len(checks) == 6 and all(p["expected"] is p["strong"] for p in checks)
        misses.append(any(p["expected"] is False and p["crossed_row"] is True for p in checks))
    return dict(carts=len(results), probes=sum(len(r["probes"]) for r in results),
                wrong_row_undetected_by_faulty_candidate=sum(misses))

def dependencies():
    revisions = read(HERE / "dependency_results.json")
    assert len(revisions["records"]) == 25
    for record in revisions["records"]:
        for arm, t in record["arms"].items():
            assert len(t["history"]) == t["rounds"]+1 and t["rounds"] <= 4
            assert all(len(h["edits"]) <= 2 for h in t["history"])
            if t["passed"]:
                assert t["rounds"] >= record["optimum"]
            if not arm.endswith("_original"):
                assert t["blocked"] == 0
    return {key:row["passed"] for key,row in revisions["summary"]["all"].items()}

if __name__ == "__main__":
    output = dict(archive=verify_archive(), evidence=evidence(), browser=browser(), dependency=dependencies())
    save(HERE / "verification.json", output)
    print(output)
