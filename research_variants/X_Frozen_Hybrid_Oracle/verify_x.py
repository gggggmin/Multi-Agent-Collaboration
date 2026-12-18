"""Independently recompute the saved comparisons and model costs."""
from collections import Counter
import hashlib
from collect_x import BENIGN,DEV,TEST,FAMILIES,HERE,healthy,read,save
from experiment_x import BUDGETS,choose,load,rule_pool,evaluate


def main():
    seal=read(HERE/"sealed.json")
    for file,digest in seal.items():
        path=(HERE.parent/"W_Relation_Discovery"/"expressions_w.py") if file=="W expressions" else HERE/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    jobs=read(HERE/"plan.json")
    dev={f:[load(j) for j in jobs if j["family"]==f and j["split"]=="development"] for f in FAMILIES}
    selections=read(HERE/"chosen_before_scoring.json")
    results=read(HERE/"outcomes.json")
    summary=read(HERE/"summary.json")
    audit={}
    held=[j for j in jobs if j["split"]=="holdout"]
    for job in jobs:
        rec=read(HERE/"observations"/f"{job['id']}.json")
        family=job["family"]
        assert healthy(rec["clean"],family)
        assert set(rec["faults"])==set((DEV if job["split"]=="development" else TEST)[family])
        assert set(rec["benign"])==set(BENIGN[family])
        assert all(healthy(t,family) for t in rec["benign"].values())
        assert all(not healthy(t,family) for t in rec["faults"].values())
    for budget in BUDGETS:
        by_method={}
        for job in held:
            key=job["id"]
            row=load(job)
            pool=read(HERE/"candidates"/f"{key}.json")
            reselected=choose(rule_pool(job["family"])+pool["initial"],dev[job["family"]],budget)
            assert reselected==selections[str(budget)][key]["hybrid"]
            for method,checks in selections[str(budget)][key].items():
                ev=evaluate(checks,row)
                got=results[str(budget)][key][method]
                assert all(got[k]==v for k,v in ev.items())
                by_method.setdefault(method,Counter()).update(clean=ev["clean"],benign=len(ev["benign"]),
                                                              killed=len(ev["detected"]))
        for method,tally in by_method.items():
            expected=summary["by_budget"][str(budget)][method]["overall"]
            assert all(expected[k]==v for k,v in tally.items())
        audit[str(budget)]=by_method
    actual=[read(p) for p in (HERE/"calls").glob("*/*.json")]
    save(HERE/"verification.json",dict(
        confirmed=audit,unique_calls=len({r["request_id"] for r in actual}),
        actual_tokens=sum(r["usage"]["total_tokens"] for r in actual),
        protocol_fix="Bool radio property removed from generic raw-row probes before LLM generation; old seal retained.",
    ))
    print("Verified all 24 trajectories and all five budgets.")


if __name__=="__main__":
    main()
