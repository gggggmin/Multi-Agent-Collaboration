"""Evaluate structured edits on deliberately corrupted Spree requirement drafts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from statistics import mean
from threading import Lock

import torch

from shared import HERE, M, archived_request, read, save
from revision import ARMS, controllers

SEMANTIC = "revise_consistency"
EVIDENCE = "refresh_evidence"
COVERAGE = "revise_coverage"
BOUNDARY = "revise_boundary"
PRIORITIES = {
    SEMANTIC: (SEMANTIC, EVIDENCE, COVERAGE, BOUNDARY),
    EVIDENCE: (EVIDENCE, SEMANTIC, COVERAGE, BOUNDARY),
    COVERAGE: (COVERAGE, BOUNDARY, SEMANTIC, EVIDENCE),
    BOUNDARY: (BOUNDARY, COVERAGE, SEMANTIC, EVIDENCE),
}
BUDGET = 4

# Issue classes are frozen before any calls. Overlap means one row can require
# separate evidence and content repairs. There is one start per recipe/module.
RECIPES = {
    "evidence": ((0, 1, 2, 3), (4,), ()),
    "consistency": ((0,), (1, 2, 3, 4), ()),
    "mixed_disjoint": ((0, 1, 2), (3, 4), (5,)),
    "mixed_overlap": ((0, 1, 2), (1, 2), (5,)),
    "coverage": ((), (), (1, 3, 5)),
}
DRAFT_ERROR = "操作成功后打开积分兑换页，系统额外发放100积分。"
WRITE = """为一个商城测试用例生成需要修改的业务字段。根据指定需求和给定缺陷，只返回 JSON。输出类型为 expected 时只返回 {"expected":"可核验的预期"}。输出类型为 full 时返回 {"pre":"前置","step":"操作","expected":"可核验的预期"}。保持原有业务要求，不引入其他功能。"""
REVIEW = """独立审核测试用例。输入为业务需求与候选用例。判断该用例是否完整体现前置条件、操作、关键预期，是否引入需求没有的功能。允许忠实改述，原文给出多种可选表现时可以选择一种。输出 JSON {"pass":true,"reason":"理由"} 或 {"pass":false,"reason":"理由"}。"""

def plans():
    modules = {}
    for job in read(M / "drafts.json"):
        module = job["id"].split("_")[0]
        modules.setdefault(module, []).extend(job["requirements"])
    jobs = []
    for module, reqs in sorted(modules.items()):
        for name, (stale, wrong, missing) in RECIPES.items():
            start = (len(jobs) * 3 + 1) % len(reqs)
            selected = (reqs + reqs)[start:start + 7]
            draft = []
            for index, requirement in enumerate(selected):
                row = {key: requirement[key] for key in ("pre", "step", "expected")}
                if index in wrong:
                    row["expected"] = DRAFT_ERROR
                row["requirement_refs"] = ["过期需求编号"] if index in stale else [requirement["name"]]
                draft.append(None if index in missing else row)
            jobs.append(dict(id=f"{module}_{name}", recipe=name, module=module,
                             seed=410 + len(jobs) % 6, requirements=selected, draft=draft))
    return jobs

def issues(job, rows, verified):
    pending = {action: [] for action in PRIORITIES}
    for index, (row, req) in enumerate(zip(rows, job["requirements"], strict=True)):
        if row is None:
            pending[COVERAGE].append(index)
            continue
        if row["requirement_refs"] != [req["name"]]:
            pending[EVIDENCE].append(index)
        check = verified.get(index)
        if row["expected"] == DRAFT_ERROR or check is False:
            pending[SEMANTIC].append(index)
    return pending

def edit(job, rows, verdicts, kind, index):
    requirement = job["requirements"][index]
    current = rows[index]
    if kind == EVIDENCE:
        rows[index] = dict(current, requirement_refs=[requirement["name"]])
        return []
    mode = "full" if current is None else "expected"
    response = archived_request("creator", WRITE, dict(requirement=requirement, current=current,
                                  output=mode), 480)
    obj = response["result"]
    fields = ("pre", "step", "expected") if mode == "full" else ("expected",)
    if not isinstance(obj, dict) or any(not isinstance(obj.get(f), str) or not obj[f].strip() for f in fields):
        return [response["request_id"]]
    candidate = {**(current or {}), **{f: obj[f] for f in fields}}
    if current is None:
        candidate["requirement_refs"] = [requirement["name"]]
    # Audit business content separately from traceability. A reference-only edit
    # cannot rewrite the scenario that was already checked.
    business = {k: candidate[k] for k in ("pre", "step", "expected")}
    review = archived_request("verifier", REVIEW, dict(requirement=requirement, case=business), 310)
    ids = [response["request_id"], review["request_id"]]
    if isinstance(review["result"], dict) and review["result"].get("pass") is True and candidate["expected"] != DRAFT_ERROR:
        rows[index] = candidate
        verdicts[index] = True
    return ids

def run(job, policy_bank, policy_locks):
    out = HERE / "revision" / (job["id"] + ".json")
    if out.exists():
        assert read(out)["job"] == job
        return
    arms = {}
    reqs = job["requirements"]
    chunks = [{"func_name": req["name"]} for req in reqs]
    for arm in ARMS:
        rows = deepcopy(job["draft"])
        previous_coverage = 0
        history, checked = [], {}
        for turn in range(1, BUDGET + 2):
            problems = issues(job, rows, checked)
            error_items = [{"type": kind, "severity": "error"} for kind in (SEMANTIC, EVIDENCE)
                           for _ in problems[kind]]
            can_accept = not any(problems.values())
            audit = dict(issues=error_items, passed=can_accept)
            with policy_locks[job["seed"]]:
                decision = policy_bank[job["seed"]][arm].decide(
                    [row for row in rows if row is not None], chunks, audit, turn, previous_coverage)
            previous_coverage = decision["state"]["coverage"]
            entry = dict(decision=decision, remaining=sum(map(len, problems.values())), edits=[], calls=[])
            history.append(entry)
            if decision["gate_allows_accept"] or turn > BUDGET:
                break
            requested = decision["action"]
            chosen = next((kind for kind in PRIORITIES.get(requested, PRIORITIES[SEMANTIC])
                           if problems[kind]), None)
            assert chosen is not None
            for index in problems[chosen][:2]:
                old = deepcopy(rows[index])
                entry["calls"].extend(edit(job, rows, checked, chosen, index))
                new = rows[index]
                changed = [k for k, value in (new or {}).items() if (old or {}).get(k) != value]
                permitted = {
                    EVIDENCE: {"requirement_refs"}, SEMANTIC: {"expected"},
                    COVERAGE: {"pre", "step", "expected", "requirement_refs"},
                }
                assert set(changed) <= permitted[chosen]
                entry["edits"].append(dict(index=index, kind=chosen, changed=changed))
        arms[arm] = dict(history=history, final=rows, passed=history[-1]["decision"]["gate_allows_accept"],
                         rounds=len(history)-1)
    save(out, dict(job=job, arms=arms))
    print(job["id"], {a: (t["passed"], t["rounds"]) for a, t in arms.items()}, flush=True)

def summary(jobs):
    rows = [read(HERE / "revision" / (j["id"] + ".json")) for j in jobs]
    report = {}
    for split in ["all", *RECIPES]:
        subset = [r for r in rows if split == "all" or r["job"]["recipe"] == split]
        report[split] = {}
        for arm in ARMS:
            traces = [r["arms"][arm] for r in subset]
            report[split][arm] = dict(n=len(traces), passed=sum(t["passed"] for t in traces),
                within_two=sum(t["passed"] and t["rounds"] <= 2 for t in traces),
                rounds=mean(t["rounds"] for t in traces),
                residual=mean(t["history"][-1]["remaining"] for t in traces))
    report["action_contrast"] = {}
    for baseline in ARMS[:-1]:
        differs = Counter()
        for row in rows:
            a, b = (row["arms"][key] for key in ("safe_bc_ppo", baseline))
            differs["different_first_fields"] += a["history"][0]["edits"] != b["history"][0]["edits"]
            differs["different_final"] += a["final"] != b["final"]
            differs["win"] += a["passed"] and not b["passed"]
            differs["loss"] += b["passed"] and not a["passed"]
        report["action_contrast"][baseline] = dict(differs)
    save(HERE / "revision_summary.json", report)
    print(report["all"], report["action_contrast"], flush=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    jobs = plans()
    path = HERE / "revision_plan.json"
    if path.exists():
        assert read(path) == jobs
    else:
        save(path, jobs)
    seeds = sorted({job["seed"] for job in jobs})
    bank = {seed: controllers(seed) for seed in seeds}
    locks = {seed: Lock() for seed in seeds}
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda job: run(job, bank, locks), jobs))
    summary(jobs)
