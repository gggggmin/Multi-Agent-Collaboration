"""Extra simulated repair batches. No browser or API calls."""
from run_direction import schedule,save,digest,OUT,method,repair_batch
from experiments.run_healing_scheduler_study import make_fault_set,evaluator
def run():
    OUT.mkdir(exist_ok=True)
    records=[]
    for structured in (True,False):
        for seed in range(7200,7240):
            rows=make_fault_set(seed,120,12,family_structured=structured,spurious_rate=.3)
            score=schedule(rows,24,seed)
            rec={'seed':seed,'family_effect':structured,'hash':digest(rows),'variant':score['count']}
            assert len(score['calls'])==24
            for p in ('fifo','greedy','budgeted_linucb','budget_transfer'):
                base=repair_batch(rows,evaluator,24,policy=p)
                assert base['llm_calls']==24
                rec[p]=base['valid_repairs']
            records.append(rec)
    save('stress',records)
    print(method.NAME,len(records))
if __name__=='__main__':run()
