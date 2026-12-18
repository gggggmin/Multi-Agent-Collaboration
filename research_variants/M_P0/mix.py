"""Exploratory sensitivity including both evidence conditions, with no re-tuning."""
from score_m import *
def run():
    d1=setup()
    d2=setup(HERE/'stress')
    data={**d1,**d2}
    assert len(data)==96
    tasks=[task(z['j']) for z in data.values()]
    context=HealingStrategySelector(allow_llm=True)
    vec=[context.context(t['diagnosis'],t['source'],1) for t in tasks]
    sim=affinities(tasks)
    feedback={k:(v['r']['clean'] is True,v['r']['gate']) for k,v in data.items()}
    records=[]
    for seed in range(50):
        o=list(range(len(tasks)))
        random.Random(seed).shuffle(o)
        records.append({a:replay([tasks[i] for i in o],[vec[i] for i in o],sim[np.ix_(o,o)],feedback,seed,a,32) for a in ARMS})
    out={b:summarize(data,records,b) for b in BUDGETS}
    save(HERE/'mixture.json',dict(budgets=out,records=records))
    print(out[24])
if __name__=='__main__':run()
