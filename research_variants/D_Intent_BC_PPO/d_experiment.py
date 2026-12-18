"""Offline schedules and held-out replication with C's frozen BC+PPO checkpoints."""
from run_direction import OUT,save,load,digest,healing,simulate,build_scenarios,json,random
from intent_bandit import dispatch
from experiments.run_healing_scheduler_study import make_fault_set,evaluator
from stable_baselines3 import PPO
from framework.rl.budgeted_healing import repair_batch
VARIANTS=('full','single','no_pool','no_explore','group_only')
def replicate():
    starts=build_scenarios(20261213,1800)
    archived=json.loads((OUT/'confirm.json').read_text())
    assert archived['input_hash']==digest(starts)
    rows={}
    for seed in range(310,316):
        name='bc_ppo_'+str(seed)
        policy=PPO.load(OUT/(name+'.zip'),device='cpu')
        r=simulate(starts,'revision_ppo',policy)
        assert r==archived['policies'][name]
        rows[name]=r['accepted']
    save('generation_checked',rows)
    print('reproduced',rows,flush=True)
def experiments():
    healing()
    d=json.loads((OUT/'healing.json').read_text())
    ablation={}
    for system,key in [('Spree','spree_live_repair_20261123'),('Flask','budgeted_healing_20261122')]:
        rows=[t for t in load(key)['matrix'] if t['system']==system]
        prev=[json.loads((OUT/(n+'_healing.json')).read_text())[system] for n in 'ABC']
        assert all(b['input_hash']==digest(rows) for b in prev)
        runs=[]
        for k,t in enumerate(d[system]['trials']):
            assert all(all(b['trials'][k][p]==t[p] for p in ('seed','order','budget','greedy','budgeted_linucb','fifo')) for b in prev)
            tasks=[rows[j] for j in t['order']]
            rec={p:t[p] for p in ('seed','budget','greedy','budgeted_linucb','fifo')}
            rec.update({n:b['trials'][k]['variant'] for n,b in zip('ABC',prev)})
            rec['full']=t['variant']
            for v in VARIANTS[1:]:
                result=dispatch(tasks,t['budget'],t['seed'],evaluator,variant=v)
                assert result['spent']==t['trace']['spent']
                rec[v]=result['count']
            runs.append(rec)
        ablation[system]=runs
    save('ablation',ablation)
def stress():
    prev=[json.loads((OUT/(n+'_stress.json')).read_text()) for n in 'ABC']
    results=[]
    for k,t in enumerate(prev[2]):
        seed=t['seed'];flag=t['family_effect']
        tasks=make_fault_set(seed,120,12,family_structured=flag,spurious_rate=.3)
        assert all(b[k]['hash']==digest(tasks) for b in prev)
        rec={p:t[p] for p in t if p!='variant'}
        rec.update({n:b[k]['variant'] for n,b in zip('ABC',prev)})
        for v in VARIANTS:
            r=dispatch(tasks,24,seed,evaluator,variant=v)
            assert r['spent']==24
            rec[v]=r['count']
        results.append(rec)
        if len(results)%20==0:print('stress',len(results),flush=True)
    save('stress',results)
def run():
    experiments()
    replicate()
    stress()
if __name__=='__main__':run()
