"""Verify W scores and diagnose a source-only probe tie-break."""
from collections import Counter
import hashlib

from collect_w import FAMILIES,HERE,healthy,read,save
from expressions_w import rule_pool, select, valid_pool
from run_w import BUDGETS,evaluate,gap,load


def main():
    for f, expected in read(HERE/"experiment_sha256.json").items():
        assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==expected
    jobs=read(HERE/"plan.json")
    dev={f:[load(j) for j in jobs if j["family"]==f and j["split"]=="development"] for f in FAMILIES}
    evals={j["id"]:load(j) for j in jobs if j["split"]=="holdout"}
    choices=read(HERE/"frozen_choices.json")
    results=read(HERE/"results.json")
    archived=read(HERE/"summary.json")
    diagnostics=Counter()
    for task,row in evals.items():
        family=row["job"]["family"]
        assert len(row["benign"])>=2 and not row["benign_noop"]
        assert all(healthy(trace,family) for trace in row["benign"].values())
        assert all(not healthy(trace,family) for trace in row["faults"].values())
        all_rule,all_initial=(set(results["all"][task][m]["detected"]) for m in ("all_rule","all_initial"))
        diagnostics["missed_by_both_full_pools"]+=len(set(row["faults"])-all_rule-all_initial)
        for budget,scenarios in choices.items():
            for method,rules in scenarios[task].items():
                recalculated=evaluate(rules,row)
                outcome=results[budget][task][method]
                assert all(recalculated[k]==outcome[k] for k in recalculated)
        if family=="handoff":
            pool=read(HERE/"candidate_pools"/f"{task}.json")
            baseline=valid_pool(rule_pool(family)+pool["initial"],dev[family])
            raw=gap(dev[family],baseline)
            assert all(key.startswith("a.") for _,key,_ in raw)
            diagnostics["handoff_source_only_gap"]+=1
    online={}
    merged={}
    for b in BUDGETS:
        sums=Counter()
        combined=Counter()
        for task,row in evals.items():
            family=row["job"]["family"]
            pool=read(HERE/"candidate_pools"/f"{task}.json")
            dev_rows=dev[family]
            full=valid_pool(rule_pool(family)+pool["initial"],dev_rows)
            # Exploratory restriction to changes in the destination under test.
            relevant=[t for i,_,t in gap(dev_rows,full) if t["b"]!=dev_rows[i]["clean"]["b"]]
            options=pool["guided"] if relevant else pool["initial"]
            for dest,assertions in ((sums,select(options,dev_rows,b,frontier=relevant)),
                                    (combined,select(full,dev_rows,b))):
                scored=evaluate(assertions,row)
                dest.update(clean=scored["clean"],benign=len(scored["benign"]),killed=len(scored["detected"]))
            sums["model_calls"]+=1+bool(relevant)
        online[str(b)]=sums
        merged[str(b)]=combined
    for b, methods in archived["by_budget"].items():
        for method,item in methods.items():
            assert item["overall"]["killed"]==sum(len(r[method]["detected"]) for r in results[b].values())
    save(HERE/"verification.json",dict(checks=diagnostics,posthoc_destination_gate=online,
                                      posthoc_rule_and_first_pool=merged))
    print("Verified all saved scores. Diagnostics:",diagnostics,flush=True)
    print("Exploratory scope and pooled comparisons at B=3",online["3"],merged["3"],flush=True)


if __name__=="__main__":
    main()
