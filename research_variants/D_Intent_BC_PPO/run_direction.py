"""Offline study. Run in each independent copy. No network calls."""
import os,sys,random,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
import torch
torch.set_num_threads(1)
import direction as method
from framework.rl.budgeted_healing import repair_batch,LOCAL_RULES,LLM,valid_repair,HealingStrategySelector
from experiments.run_generation_policy_benchmark import build_scenarios,_choose_action,SafeGenerationEnv
OUT=ROOT/'study'
DATA=ROOT/'artifacts/experiments'
def load(name):
    return json.loads((DATA/name/'results.json').read_text(encoding='utf8'))
def save(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def simulate(scenarios,policy,model):
    outcomes=[]; costs=[]; unsafe=0; edits=[]
    env=SafeGenerationEnv({'max_iterations':4})
    for case in scenarios:
        obs,_=env.reset(seed=case['transition_seed'],options={'state':case['state']})
        seq=''
        while True:
            action=_choose_action(policy,env,obs,env.iteration,model)
            seq+=str(action)
            obs,_,term,cut,info=env.step(action)
            if term or cut: break
        assert len(seq)<=4
        outcomes.append(int(info['accepted']))
        unsafe+=int(info['unsafe_accept'])
        costs.append(info['accumulated_cost'])
        edits.append(seq)
    return dict(accepted=sum(outcomes),n=len(outcomes),unsafe=unsafe,mean_cost=float(np.mean(costs)),outcomes=outcomes,actions=edits)

def schedule(tasks,budget,seed,ranker_type=method.Ranker):
    if ranker_type is method.Ranker:
        return method.dispatch(tasks,budget,seed,lambda t,a:t["outcomes"][a])
    # Keep outcomes behind evaluate(), give the ranker observable fields only.
    selector=HealingStrategySelector(allow_llm=True)
    pending=[];vectors=[];local=[];calls=[];obs=[]
    for i,t in enumerate(tasks):
        rule=LOCAL_RULES.get(t['diagnosis']['category'])
        if rule and valid_repair(t['outcomes'][rule]):
            local.append(i);continue
        pending.append(i)
        obs.append({k:t[k] for k in ('diagnosis','source')})
        vectors.append(selector.context(t['diagnosis'],t['source'],1+bool(rule)))
    if pending:
        ranker=ranker_type(obs,vectors,seed)
        queue=list(range(len(pending)))
        while queue and len(calls)<budget:
            j=ranker.choose(queue);queue.remove(j)
            i=pending[j]
            ok=valid_repair(tasks[i]['outcomes'][LLM])
            ranker.observe(j,ok)
            calls.append([i,int(ok)])
    assert len({i for i,_ in calls})==len(calls)<=budget
    return dict(count=len(local)+sum(y for _,y in calls),local=local,calls=calls)

def healing():
    results={}
    for name,archive in [('Spree','spree_live_repair_20261123'),('Flask','budgeted_healing_20261122')]:
        rows=[x for x in load(archive)['matrix'] if x['system']==name]
        assert len(rows)==24
        trials=[]
        for seed in range(10):
            order=list(range(len(rows)));random.Random(seed).shuffle(order)
            tasks=[rows[j] for j in order]
            for b in (6,12,20):
                result=schedule(tasks,b,seed)
                trial=dict(seed=seed,order=order,budget=b,variant=result['count'],trace=result)
                for p in ('fifo','greedy','budgeted_linucb'):
                    baseline=repair_batch(tasks,lambda t,a:t['outcomes'][a],b,policy=p)
                    assert baseline['llm_calls']==len(result['calls'])
                    trial[p]=baseline['valid_repairs']
                trials.append(trial)
        results[name]=dict(input_hash=digest(rows),n=len(rows),trials=trials)
        print(name,[(b,np.mean([t['variant'] for t in trials if t['budget']==b]).item()) for b in (6,12,20)],flush=True)
    save('healing',results)

if __name__=='__main__':
    from d_experiment import run
    run()
