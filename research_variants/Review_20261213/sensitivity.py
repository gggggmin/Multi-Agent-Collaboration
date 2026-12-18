"""Supplementary checks on the original 48 records and on 40 excluding missing features."""
from review import *
from innovation2_intent_voi import IntentVOIBandit
from unittest.mock import patch

def compare(data, budget, explore):
    # Preserve every other operation, including the original shared task features.
    records=[]
    init=IntentVOIBandit.__init__
    def configure(self,*args,**kw):
        init(self,*args,**kw)
        if not explore:
            self.voi_gamma=0.0
    with patch.object(IntentVOIBandit,'__init__',configure):
        for seed in range(50):
            order=list(data)
            random.Random(seed).shuffle(order)
            pages=[dict(r,family=page_type(r['source']),scenario=page_type(r['source'])) for r in order]
            rec={}
            for label,group,variant in [('original',order,'full'),('off',order,'no_family'),('page',pages,'full')]:
                result=dispatch_intent_voi(group,budget,seed,evaluator,variant=variant)
                assert result["calls"]==budget and not result["local_count"]
                rec[label]=result["true_valid_repairs"]
            records.append(rec)
    return dict(mean={k:statistics.mean(x[k] for x in records) for k in records[0]},orders=records)

if __name__=='__main__':
    torch.set_num_threads(1)
    rows=read('Live_LLM_Hard_Healing/results_live_48.json')["matrix"]
    trimmed=[r for r in rows if r["family"]!="legacy_unmapped_contract"]
    assert len(trimmed)==40
    results={}
    for b in [16,24]:
        for data,explore in [(rows,False),(trimmed,True)]:
            key=f"n{len(data)}_b{b}_voi{int(explore)}"
            results[key]=compare(data,b,explore)
            print(key,results[key]["mean"],flush=True)
    (HERE/'sensitivity.json').write_text(json.dumps(results,indent=2),encoding="utf-8")
