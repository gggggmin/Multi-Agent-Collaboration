"""Compare dispatch with and without eligible deterministic field binding."""
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
N = HERE.parent / "N_Constrained_Revision"
M = HERE.parent / "M_P0"

def read(path):
    return json.loads(path.read_text("utf8"))

def candidates(folder):
    jobs = {}
    for p in (folder/"measured").glob("*.json"):
        record = read(p)
        proposal = read(folder/"patches"/p.name)
        assert record["request_id"] == proposal["request_id"]
        jobs[p.stem] = dict(result=record,tokens=proposal["tokens"])
    return jobs

def grade(trace, records, budget):
    picked = [row["id"] for row in trace[:budget]]
    assert len(picked) == len(set(picked)) == budget
    chosen = [records[key] for key in picked]
    return dict(effective=sum(x["result"]["gate"] and x["result"]["independent"]=="supported" for x in chosen),
                false_accept=sum(x["result"]["gate"] and x["result"]["independent"]=="invalid" for x in chosen),
                tokens=sum(x["tokens"] for x in chosen))

def report():
    baseline = candidates(M)
    carts = candidates(N/"structured_cart")
    assert len(baseline)==60 and len(carts)==36
    combined = dict(baseline, **carts)
    known = {}
    for key in sorted(carts):
        job = read(M/"stress"/"fixtures"/(key+".json"))
        # Suitability is decided using the contract and page type known before
        # executing any candidate. Retain failures in the LLM queue if needed.
        if job["family"] in ("page3","drawer3") and job["fields"]==["target item row price","target item row quantity"]:
            bound = read(N/"field_bound_cart"/(key+".json"))
            known[key] = bound["result"]
    local_accepted = {k for k,r in known.items() if r["gate"]}
    supported = sum(known[k]["independent"] == "supported" for k in local_accepted)
    assert len(known) == 36 and len(local_accepted) == 36
    plain = read(N/"scheduling"/"N_mixed.json")["records"]
    after = read(N/"scheduling"/"M_main.json")["records"]
    comparison = {}
    for budget in (8,16,24,32):
        result = {}
        for arm in ("off","fixed","adaptive","local"):
            metrics = {}
            for mode,archive,data in [("llm_only",plain,combined),("local_first",after,baseline)]:
                entries = [grade(row[arm],data,budget) for row in archive]
                metrics[mode] = {key:mean(x[key] for x in entries) for key in entries[0]}
                metrics[mode]["mean_local_accepted"] = len(local_accepted) if mode=="local_first" else 0
                if mode == "local_first":
                    metrics[mode]["effective"] += supported
                    metrics[mode]["false_accept"] += sum(known[k]["independent"]=="invalid" for k in local_accepted)
            result[arm] = metrics
        comparison[budget] = result
    return dict(eligible=len(known), gate_accepted=len(local_accepted), verified=supported, comparisons=comparison)

if __name__ == "__main__":
    result = report()
    (HERE/"rule_first_results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result["comparisons"][24])
