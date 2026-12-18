"""Extra fixed-vs-adaptive comparison on historical K. No K files written."""
from score_m import *
sys.path.insert(0,str(HERE.parent/'L_Cart_Action_Gate'))
from spree_sensitivity import model_inputs
root=K/'study_complex'
archive=read(root/'spree_analysis.json')
jobs={p.stem:read(p) for p in sorted((root/'fixtures').glob('*.json'))}
tasks=model_inputs(jobs)
encoder=HealingStrategySelector(allow_llm=True)
vec=[encoder.context(t['diagnosis'],t['source'],1) for t in tasks]
sim=affinities(tasks)
data={}
for k,j in jobs.items():
    p=read(root/'replies'/(k+'.json'))
    r=read(root/'measured'/(k+'.json'))
    assert p['fixture_hash']==digest(j) and p['request_id']==r['request_id']
    data[k]=dict(j=j,p=dict(tokens=p['usage']['total_tokens']),r=dict(r,gate=r['gate_passed']))
feedback={k:(d['r']['clean'] is True,d['r']['gate']) for k,d in data.items()}
traces=[]
for seed in range(50):
    order=list(range(len(tasks)))
    random.Random(seed).shuffle(order)
    rec={a:replay([tasks[i] for i in order],[vec[i] for i in order],sim[np.ix_(order,order)],feedback,seed,a,32) for a in ARMS}
    for a,old in [('off','disabled'),('adaptive','adaptive')]:
        assert [t['id'] for t in rec[a]]==[t['id'] for t in archive['records'][seed][old]]
    traces.append(rec)
summary={b:summarize(data,traces,b) for b in BUDGETS}
save(HERE/'K_extra.json',dict(budgets=summary,records=traces))
print(summary[24])
