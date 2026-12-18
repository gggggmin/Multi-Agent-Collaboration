"""Read-only reanalysis of archived model outputs. No patch execution or API calls."""
import json, re, random, sys, statistics, hashlib
from pathlib import Path
from collections import Counter
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"Final_Thesis_Suite"))
from innovation2_intent_voi import dispatch_intent_voi, evaluator

def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))

def page_type(source):
    # Inferred final template from the broken test and Flask's unauthenticated redirect.
    # No access to task ID, repair, category, family or outcome.
    steps = re.findall(r"""page\.(?:goto\([^)\n]+?\+\s*['"](/[^'"]*)|wait_for_url\(['"]\*\*(/[^'"]*))""",source)
    urls = [(a or b).split('?')[0] for a,b in steps]
    last = urls[-1]
    if last.startswith('/order/'):
        return 'order'
    if last == '/checkout' and '/login' not in urls:
        return 'login'
    return {'/':'index','/login':'login','/cart':'cart','/checkout':'checkout'}[last]

def replay(rows, budgets, reference):
    assignments={r["id"]:page_type(r["source"]) for r in rows}
    print(Counter(assignments.values()),flush=True)
    results={}
    for b in budgets:
        record=[]
        for seed in range(50):
            order=list(rows)
            random.Random(seed).shuffle(order)
            pages=[dict(r,family=assignments[r['id']],scenario=assignments[r['id']]) for r in order]
            vals={}
            for label,group,variant in [('original',order,'full'),('off',order,'no_family'),('page',pages,'full')]:
                run=dispatch_intent_voi(group,b,seed,evaluator,variant=variant)
                assert run["calls"]==b and run["local_count"]==0
                vals[label]=run["true_valid_repairs"]
            record.append(vals)
        stats={k:statistics.mean(x[k] for x in record) for k in record[0]}
        for k,v in [('original','full'), ('off','no_family')]:
            assert stats[k]==reference[str(b)]["true_valid"]["intent_voi_"+v],(k,b,stats)
        for label in ['original','page']:
            diff=[x[label]-x['off'] for x in record]
            stats[label+"_diff"]=statistics.mean(diff)
            stats[label+"_wtl"]=[sum(d>0 for d in diff),diff.count(0),sum(d<0 for d in diff)]
        results[b]=dict(stats=stats,orders=record)
        print(b,stats,flush=True)
        (HERE/'replay.json').write_text(json.dumps(dict(assignments=assignments,results=results),indent=2),encoding="utf-8")

if __name__=='__main__':
    torch.set_num_threads(1)
    src="Live_LLM_Hard_Healing/"
    rows=read(src+"results_live_48.json")["matrix"]
    assert len(set(r["id"] for r in rows))==48
    replay(rows,[16,8,24,32],read(src+"analysis_live_48.json")["replay_50_orders"])
