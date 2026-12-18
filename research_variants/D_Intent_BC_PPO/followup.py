"""Exploratory lookahead after first ablation. Original ablation files are retained."""
from d_experiment import *
import c_method
from run_direction import schedule
def followup():
    old=json.loads((OUT/'ablation.json').read_text())
    for system,key in [('Spree','spree_live_repair_20261123'),('Flask','budgeted_healing_20261122')]:
        rows=[t for t in load(key)['matrix'] if t['system']==system]
        for t in old[system]:
            tasks=rows.copy();random.Random(t['seed']).shuffle(tasks)
            r=dispatch(tasks,t['budget'],t['seed'],evaluator,variant='lookahead')
            t.update(lookahead=r['count'],trace=r)
    save('followup',old)
    samples=[]
    for structured in [True,False]:
        for seed in range(8400,8440):
            tasks=make_fault_set(seed,120,12,family_structured=structured,spurious_rate=.3)
            rec=dict(seed=seed,family_effect=structured,hash=digest(tasks))
            for v in ('full','no_explore','lookahead','group_only'):
                r=dispatch(tasks,24,seed,evaluator,variant=v)
                assert r['spent']==24
                rec[v]=r['count']
            rec['C']=schedule(tasks,24,seed,ranker_type=c_method.Ranker)['count']
            for key in ('greedy','budgeted_linucb','budget_transfer'):
                rec[key]=repair_batch(tasks,evaluator,24,policy=key)['valid_repairs']
            samples.append(rec)
            if len(samples)%20==0:print('fresh batches',len(samples),flush=True)
    save('fresh',samples)
if __name__=='__main__':followup()
