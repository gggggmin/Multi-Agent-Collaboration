"""Replay archived DeepSeek edits with a citation prerequisite on semantic edits."""
from collections import deque
from itertools import combinations
from statistics import mean

import torch

from paths_o import HERE, N, read, save
from scoped_revision import COVERAGE, DRAFT_ERROR, EVIDENCE, PRIORITIES, SEMANTIC, controllers

KINDS = (EVIDENCE, SEMANTIC, COVERAGE)
BUDGET = 4

def defects(job):
    kinds = {key: set() for key in KINDS}
    for i, (row, req) in enumerate(zip(job["draft"], job["requirements"], strict=True)):
        if row is None:
            kinds[COVERAGE].add(i)
            continue
        if row["requirement_refs"] != [req["name"]]:
            kinds[EVIDENCE].add(i)
        if row["expected"] == DRAFT_ERROR:
            kinds[SEMANTIC].add(i)
    return kinds

def available(pending):
    return {
        EVIDENCE: pending[EVIDENCE],
        SEMANTIC: pending[SEMANTIC] - pending[EVIDENCE],
        COVERAGE: pending[COVERAGE],
    }

def shortest(kinds):
    """Offline minimum, allowing a different pair of ready cases on each turn."""
    start = tuple(frozenset(kinds[k]) for k in KINDS)
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        state, taken = queue.popleft()
        if not any(state):
            return taken
        for index, options in enumerate(available(dict(zip(KINDS, state))).values()):
            for chosen in combinations(sorted(options), min(2, len(options))):
                if not chosen:
                    continue
                candidate = list(state)
                candidate[index] = state[index].difference(chosen)
                next_state = tuple(candidate)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, taken + 1))
    raise AssertionError("dependent edits must have a feasible ordering")

def simulate(job, archive, policy, mode):
    pending = defects(job)
    canonical = archive["arms"]["audit_rule"]["final"]
    rows = [dict(row) if row else None for row in job["draft"]]
    history = []
    previous_coverage = 0.0
    references = [{"func_name": req["name"]} for req in job["requirements"]]
    for turn in range(1, BUDGET + 2):
        clean = not any(pending.values())
        audit = {
            "issues": [{"type": kind, "severity": "error"} for kind in (EVIDENCE, SEMANTIC)
                       for _ in pending[kind]],
            "passed": clean,
        }
        choice = policy.decide([row for row in rows if row], references, audit, turn, previous_coverage)
        previous_coverage = choice["state"]["coverage"]
        entry = dict(state=choice["state"], requested=choice["action"], edits=[],
                     remaining={kind: sorted(items) for kind, items in pending.items()})
        history.append(entry)
        if clean:
            assert choice["gate_allows_accept"]
            break
        if turn > BUDGET:
            break
        ready = available(pending)
        candidates = pending if mode == "original" else ready
        action = next(key for key in PRIORITIES.get(choice["action"], PRIORITIES[SEMANTIC])
                      if candidates.get(key))
        entry["executed"] = action
        if mode == "unlock_first" and action == EVIDENCE:
            order = sorted(candidates[action], key=lambda i: (i not in pending[SEMANTIC], i))
        else:
            order = sorted(candidates[action])
        for index in order[:2]:
            allowed = index in ready[action]
            entry["edits"].append(dict(index=index, applied=allowed))
            if not allowed:
                continue
            if action == EVIDENCE:
                rows[index]["requirement_refs"] = canonical[index]["requirement_refs"]
            elif action == SEMANTIC:
                rows[index]["expected"] = canonical[index]["expected"]
            else:
                rows[index] = dict(canonical[index])
            pending[action].remove(index)
    return dict(passed=not any(pending.values()), rounds=len(history)-1,
                blocked=sum(not e["applied"] for h in history for e in h["edits"]),
                history=history, final=rows)

def main():
    torch.set_num_threads(1)
    results = []
    for job in read(N / "revision_plan.json"):
        archive = read(N / "revision" / (job["id"] + ".json"))
        assert archive["job"] == job and all(t["passed"] for t in archive["arms"].values())
        policies = controllers(job["seed"])
        results.append(dict(id=job["id"], recipe=job["recipe"], optimum=shortest(defects(job)),
                            arms={f"{name}_{mode}": simulate(job, archive, policy, mode)
                                  for name, policy in policies.items()
                                  for mode in ("original", "ready", "unlock_first")}))
    by_group = {}
    for group in ["all", "mixed_overlap"]:
        subset = [r for r in results if group == "all" or r["recipe"] == group]
        by_group[group] = {}
        for key in subset[0]["arms"]:
            rows = [r["arms"][key] for r in subset]
            by_group[group][key] = dict(n=len(rows), passed=sum(r["passed"] for r in rows),
                blocked=sum(r["blocked"] for r in rows), mean_rounds=mean(r["rounds"] for r in rows),
                optimum=sum(r["passed"] and r["rounds"] == j["optimum"] for r,j in zip(rows,subset)),
                early={b:sum(r["passed"] and r["rounds"]<=b for r in rows) for b in (2,3,4)})
    save(HERE / "dependency_results.json", dict(summary=by_group, records=results))
    print(by_group)

if __name__ == "__main__":
    main()
