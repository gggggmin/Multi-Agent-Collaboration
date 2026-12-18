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

def local_study():
    rows=[]
    for trial in load('spree_live_generation_20261123')['trials']:
        hist=trial['history']
        for prev,nxt in zip(hist,hist[1:]):
            issues=prev['audit_result']['issues']
            bad={i.get('test_id') for i in issues}
            old=prev['cases']; full=nxt['cases']
            local=method.merge(old,full,issues)
            assert len(old)==len(local)
            def altered(cases):
                current={c['test_id']:c for c in cases}
                return [c['test_id'] for c in old if current.get(c['test_id'])!=c]
            row={'module':trial['module'],'iteration':prev['iteration']}
            for label,cases in [('full',full),('local',local)]:
                changed=altered(cases)
                row[label+'_flagged']=sum(i in bad for i in changed)
                row[label+'_other']=sum(i not in bad for i in changed)
            row['flagged']=sum(c['test_id'] in bad for c in old)
            row['other']=len(old)-row['flagged']
            assert row['local_other']==0
            rows.append(row)
    assert rows
    save('local',rows)

def retrieval():
    from framework.rag import DocumentParser
    docs=DocumentParser().parse_all('experiments/requirements')
    gt=json.loads(Path('experiments/ground_truth.json').read_text(encoding='utf8'))
    engine=method.Retriever(docs)
    report=[]
    for c in gt:
        gold={'按分类筛选-手机':'按分类筛选（正向）'}.get(c['requirement'],c['requirement'])
        rec={'id':c['test_id'],'module':c['module'],'expected_ref':gold,'original':c['requirement']}
        for name,hybrid in [('tfidf',False),('hybrid',True)]:
            names=[r.func_name for r in engine.rank(c['module'],c['steps'],hybrid=hybrid)]
            assert names.count(gold)==1
            rec[name]=names.index(gold)+1
            rec[name+'_top3']=names[:3]
        report.append(rec)
    save('retrieval',report)

def run():
    OUT.mkdir(exist_ok=True)
    started=time.time()
    print(method.NAME,'begin',started,flush=True)
    if method.NAME=='A':local_study()
    if method.NAME=='B':retrieval()
    healing()
    starts=build_scenarios(20261212,900)
    unseen=build_scenarios(20261213,1800)
    res={'input_hash':digest(starts),'policies':{}}
    confirm={'input_hash':digest(unseen),'policies':{}}
    for name in ('defects_first_rule','audit_threshold_rule'):
        res['policies'][name]=simulate(starts,name,None)
        confirm['policies'][name]=simulate(unseen,name,None)
    for name,model in method.models(OUT):
        r=simulate(starts,'revision_ppo',model)
        res['policies'][name]=r
        confirm['policies'][name]=simulate(unseen,'revision_ppo',model)
        print(name,r['accepted'],r['unsafe'],flush=True)
        save('simulation',res)
    save('simulation',res)
    save('confirm',confirm)
    save('run',dict(name=method.NAME,start=started,end=time.time(),python=sys.version,torch=torch.__version__,numpy=np.__version__,source={f:digest(Path(f).read_text(encoding='utf8')) for f in ['direction.py','run_direction.py']}))
    print('complete',method.NAME,flush=True)
if __name__=='__main__':run()
