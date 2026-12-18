"""Deploy the learned action ordering on O's fixed, successful edit archive."""
from pathlib import Path
from statistics import mean
import sys

from stable_baselines3 import PPO
import torch

from benchmark import write, SEEDS
from environment import observation

HERE = Path(__file__).resolve().parent
O = HERE.parent / "O_Dependency_And_Cart"
sys.path.insert(0, str(O))
from dependency_replay import COVERAGE, EVIDENCE, SEMANTIC, N, read
from scoped_revision import DRAFT_ERROR

def deploy(job, archive, model, detailed):
    """Use the same actions and maximum capacity as the O executor."""
    rows = [dict(row) if row else None for row in job["draft"]]
    canonical = archive["arms"]["audit_rule"]["final"]
    kinds = (EVIDENCE, SEMANTIC, COVERAGE)
    edit_log = []
    projections = 0
    for step in range(4):
        e = [i for i,r in enumerate(rows) if r and r["requirement_refs"] != canonical[i]["requirement_refs"]]
        s = [i for i,r in enumerate(rows) if r and r["expected"] == DRAFT_ERROR]
        c = [i for i,r in enumerate(rows) if r is None]
        linked = set(e).intersection(s)
        ready = (sorted(e,key=lambda i:(i not in linked,i)), [i for i in s if i not in linked],c)
        if not any(ready):
            break
        counts = (len(e)-len(linked), len(linked), len(ready[1]), len(c))
        x = observation(counts,(1.,1.,1.),4-step,detailed)
        requested = int(model.predict(x,deterministic=True)[0])
        executed = requested if ready[requested] else next(i for i,r in enumerate(ready) if r)
        projections += requested != executed
        chosen = ready[executed][:2]
        for i in chosen:
            if kinds[executed] == EVIDENCE:
                rows[i]["requirement_refs"] = canonical[i]["requirement_refs"]
            elif kinds[executed] == SEMANTIC:
                rows[i]["expected"] = canonical[i]["expected"]
            else:
                rows[i] = dict(canonical[i])
        edit_log.append(dict(requested=kinds[requested], executed=kinds[executed], indices=list(chosen)))
    # O preserves other fields byte for byte, allowing a direct final-row check.
    passed = rows == canonical
    return dict(passed=passed, rounds=len(edit_log), projections=projections, edits=edit_log)

if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    for arm in ("aggregate","dependency"):
        rows = []
        for seed in SEEDS:
            model = PPO.load(HERE/"models"/f"{arm}_ppo_{seed}.zip",device="cpu")
            jobs = []
            for job in read(N/"revision_plan.json"):
                first = read(N/"revision"/(job["id"]+".json"))
                assert first["job"] == job
                report = deploy(job,first,model,arm=="dependency")
                jobs.append(dict(id=job["id"], **report))
            rows.append(dict(seed=seed, results=jobs, passed=sum(r["passed"] for r in jobs),
                             rounds=mean(r["rounds"] for r in jobs)))
        results[arm] = rows
    write("archived_check.json",results)
    print({k:[(x["passed"],x["rounds"]) for x in v] for k,v in results.items()})
