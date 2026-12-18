"""Paired replay with immutable candidate data. No model or browser access needed."""
from common_m import *
import numpy as np,torch,random
from statistics import mean
from collections import Counter
from adaptive import SimilarityBandit,IntentVOIBandit,affinities
from framework.rl.contextual_healing_bandit import HealingStrategySelector
torch.set_num_threads(1)
ARMS=['off','fixed','adaptive']
BUDGETS=[8,16,24,32]
def setup(folder=HERE):
    hashes=read(folder/'frozen.json')
    data={}
    for key in sorted(hashes):
        j,p,r=[read(folder/d/(key+'.json')) for d in ('fixtures','patches','measured')]
        assert j['id']==p['id']==r['id']==key and p['request_id']==r['request_id']
        assert digest(j)==hashes[key]==p['hash'] and j['precheck']==dict(reference=True,broken=False)
        data[key]=dict(j=j,p=p,r=r)
    assert len(set(d['p']['request_id'] for d in data.values()))==len(data)==(60 if folder==HERE else 36)
    return data
def task(j):
    lines=[]
    for slug in j['items']:
        lines.extend([f"page.goto(base + {'/products/'+slug!r})",'page.get_by_role("button").click()'])
    if j['family'] not in ('quantity','drawer3'):lines.append(f"page.goto(base + {j['route']!r})")
    for c in j['broken']:
        suffix=f".nth({c['index']})" if 'index' in c else ''
        fn="is_enabled" if c['read']=='enabled' else 'inner_text'
        lines.append(f"assert page.locator({c['selector']!r}){suffix}.{fn}() == {c['expected']!r}")
    return dict(id=j['id'],family=j['family'],diagnosis=j['diagnosis'],contract=j['contract'],source='\n'.join(lines))
def replay(tasks,vec,sim,feedback,seed,arm,limit):
    if arm=='off':agent=IntentVOIBandit(tasks,vec,seed,variant='no_family',voi_gamma=0)
    else:agent=SimilarityBandit(tasks,vec,seed,weights=sim,adaptive=arm=='adaptive')
    pending=list(range(len(tasks)))
    chosen=[]
    for _ in range(limit):
        idx=agent.choose(pending)
        pending.remove(idx)
        key=tasks[idx]['id']
        weights=[round(agent.sharing_weight(h),6) for h in [0,1]] if arm!='off' else [0,0]
        chosen.append(dict(id=key,weights=weights))
        agent.observe_pair(idx,*feedback[key])
    return chosen
def metrics(data,keys):
    rows=[data[t['id']] for t in keys]
    ok=Counter(x['r']['independent'] for x in rows if x['r']['gate'])
    bad=Counter(x['r']['independent'] for x in rows if not x['r']['gate'])
    return dict(valid=ok['supported'],missed=ok['invalid'],rejected_valid=bad['supported'],
                uncertain_accepted=ok['uncertain'],tokens=sum(x['p']['tokens'] for x in rows))
def summarize(data,traces,b):
    measures={a:[metrics(data,t[a][:b]) for t in traces] for a in ARMS}
    means={a:{k:mean(r[k] for r in rows) for k in rows[0]} for a,rows in measures.items()}
    delta={}
    for x,y in [('adaptive','off'),('adaptive','fixed'),('fixed','off')]:
        d=[v['valid']-w['valid'] for v,w in zip(measures[x],measures[y])]
        delta[x+'-'+y]=dict(mean=mean(d),wins=sum(n>0 for n in d),ties=d.count(0),losses=sum(n<0 for n in d),
                             same_set=sum({r['id'] for r in t[x][:b]}=={r['id'] for r in t[y][:b]} for t in traces))
    return dict(means=means,delta=delta)
def sample(rows):
    counter=Counter(v['r']['independent'] for v in rows)
    return dict(n=len(rows),clean=sum(x['r']['clean'] is True for x in rows),labels=dict(counter),
                **metrics({x['j']['id']:x for x in rows},[x['j'] for x in rows]))
def main():
    stress='stress' in sys.argv
    folder=HERE/'stress' if stress else HERE
    data=setup(folder)
    tasks=[task(d['j']) for d in data.values()]
    encoder=HealingStrategySelector(allow_llm=True)
    vec=[encoder.context(t['diagnosis'],t['source'],1) for t in tasks]
    sim=affinities(tasks)
    feedback={k:(d['r']['clean'] is True,d['r']['gate']) for k,d in data.items()}
    allrows=list(data.values())
    report=dict(all=sample(allrows),family={},level={},budgets={},leave_one_out={})
    for field in ['family','level']:
        for name in sorted({r['j'][field] for r in allrows}):
            report[field][name]=sample([r for r in allrows if r['j'][field]==name])
    print(report,flush=True)
    for group in [None]+([] if stress else list(range(15))):
        traces=[]
        dest=folder/'replay'/f'{group}.json'
        for seed in range(50):
            order=list(range(len(tasks)))
            random.Random(seed).shuffle(order)
            order=[i for i in order if allrows[i]['j']['block']!=group]
            sub=[tasks[i] for i in order]
            vectors=[vec[i] for i in order]
            similarity=sim[np.ix_(order,order)]
            traces.append({a:replay(sub,vectors,similarity,feedback,seed,a,32 if group is None else 24) for a in ARMS})
        save(dest,traces)
        if group is None:
            report['budgets']={b:summarize(data,traces,b) for b in BUDGETS}
            print(report['budgets'],flush=True)
        else:
            report['leave_one_out'][group]=summarize(data,traces,24)
            print(group,report['leave_one_out'][group]['delta']['adaptive-fixed']['mean'],flush=True)
        save(folder/'repair_results.json',report)
if __name__=='__main__':main()
