"""Reload saved PPO checkpoints and reproduce 60 evenly spaced holdout decisions per model."""
from run_direction import method,OUT,DATA,build_scenarios,simulate,digest,json,save
from stable_baselines3 import PPO
import numpy as np
def check():
    data=json.loads((OUT/'confirm.json').read_text(encoding='utf8'))
    scenarios=build_scenarios(20261213,1800)
    assert data['input_hash']==digest(scenarios)
    checked=[]
    for k,r in data['policies'].items():
        policy='revision_ppo'
        if k.endswith('_rule'):
            model=None;policy=k
        else:
            path=(DATA/'ppo_replication_20261127/retrained_50k'/('fresh_manual_ppo_'+k.split('_')[-1]+'.zip')
                  if k.startswith('frozen_') else OUT/(k+'.zip'))
            model=PPO.load(path,device='cpu')
        replay=simulate(scenarios[::30],policy,model)
        for f in ('outcomes','actions'):assert r[f][::30]==replay[f],k
        checked.append(k)
    if method.NAME=='B':
        from framework.rag import DocumentParser
        rows=json.loads((OUT/'retrieval.json').read_text(encoding='utf8'))
        gt=json.loads((OUT.parent/'experiments/ground_truth.json').read_text(encoding='utf8'))
        retriever=method.Retriever(DocumentParser().parse_all('experiments/requirements'))
        for original,r in zip(gt,rows,strict=True):
            for key in ('tfidf','hybrid'):
                names=[d.func_name for d in retriever.rank(original['module'],original['steps'],hybrid=key=='hybrid')]
                assert names[:3]==r[key+'_top3'] and names.index(r['expected_ref'])+1==r[key]
    save('verified',{'policies':checked,'samples_per_policy':60,'retrieval_queries':80 if method.NAME=='B' else 0})
    print(method.NAME,len(checked),'policies verified')
if __name__=='__main__':check()
