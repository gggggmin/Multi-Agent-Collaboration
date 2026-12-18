"""Controlled DeepSeek test of current versus mislinked requirement evidence."""
from concurrent.futures import ThreadPoolExecutor
import hashlib

from paths_o import HERE, N, read, save
from shared import archived_request
import common_m

common_m.HERE = HERE

EDIT = """恢复商城测试用例的预期字段。参照提供的需求证据，结合前置和操作，输出 JSON {"expected":"可观察、可验证的结果"}。如果证据与操作无关、无法可靠推断业务预期，输出 {"expected":null}。不要假设隐藏需求。"""
AUDIT = """核对给定商城测试的预期是否准确覆盖规范写出的主要业务结果，并与当前操作相符。规范中的等价或选项可保留，禁止无依据的业务。输出 JSON {"pass":true,"reason":"理由"} 或 {"pass":false,"reason":"理由"}。"""

def plan():
    pairs = []
    for job in read(N / "revision_plan.json"):
        if job["recipe"] != "mixed_overlap":
            continue
        for index in (1, 2):
            req = job["requirements"][index]
            distractor = job["requirements"][(index+3) % len(job["requirements"])]
            assert req["name"] != distractor["name"]
            pairs.append(dict(id=f"{job['module']}_{index}", truth=req, stale=distractor,
                              draft=job["draft"][index]))
    return pairs

def evaluate(pair):
    path = HERE / "evidence_pairs" / (pair["id"] + ".json")
    if path.exists():
        return read(path)
    observations = {}
    order = ["stale", "truth"]
    if hashlib.sha256(pair["id"].encode()).digest()[0] % 2:
        order.reverse()
    for label in order:
        draft = {k: pair["draft"][k] for k in ("pre", "step", "expected")}
        answer = archived_request("evidence_edit", EDIT, dict(case=draft, evidence=pair[label]), 360)
        obj = answer["result"]
        line = obj.get("expected") if isinstance(obj, dict) else None
        if isinstance(line, str) and line.strip():
            review = archived_request("evidence_audit", AUDIT, dict(requirement=pair["truth"],
                                       case=dict(draft, expected=line)), 320)
            r = review["result"]
            result = "pass" if isinstance(r, dict) and r.get("pass") is True else "wrong"
            audit_id = review["request_id"]
        elif isinstance(obj, dict) and "expected" in obj and line is None:
            result, audit_id = "abstain", None
        else:
            result, audit_id = "invalid_format", None
        observations[label] = dict(result=result, request_id=answer["request_id"],
                                   audit_id=audit_id, outcome=line)
    result = dict(pair=pair, arms=observations)
    save(path, result)
    print(pair["id"], [observations[key]["result"] for key in ("stale","truth")], flush=True)
    return result

if __name__ == "__main__":
    jobs = plan()
    assert len(jobs) == 10
    save(HERE / "evidence_plan.json", jobs)
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(evaluate, jobs))
    save(HERE / "evidence_results.json", result)
