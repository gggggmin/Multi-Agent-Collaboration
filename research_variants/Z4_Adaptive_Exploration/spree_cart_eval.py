"""Follow-up real Spree cart workload, after an all-zero empty-cart navigation pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import random
from adaptive import explore
from spree_eval import SpreeEnvironment,ACTIONS,AIDX,PRODUCTS

HERE=Path(__file__).resolve().parent
SEEDS=(8501,8502,8503,8504,8505)
METHODS=('bfs','count','count_adaptive','z3','full','action_only')
BUDGET=40

class CartWorkload(SpreeEnvironment):
    def __init__(self,seed):
        super().__init__()
        rng=random.Random(seed)
        # Independent workload fixture: a normal cart containing two or three distinct products.
        self.initial_products=rng.sample(list(range(len(PRODUCTS))),2+seed%2)
        self.setup_operations=0
        self.composite_operations=0
        self.setup_failures=0
        for i in range(len(PRODUCTS)):
            row=self.action_features[AIDX['visit:'+str(i)]]
            row[:]=0;row[4]=1;row[-1]=i/len(PRODUCTS)

    def reset(self):
        for attempt in range(2):
            state=super().reset()
            failed=False
            for i in self.initial_products:
                for action in (AIDX['visit:'+str(i)],AIDX['add']):
                    self.setup_operations+=1
                    state,terminal,_,_=super().step(state,action)
                    if terminal:
                        failed=True;break
                if failed:break
            if not failed:
                self.setup_operations+=1
                state,terminal,_,_=super().step(state,AIDX['cart'])
                if not terminal and state['rows']=={i:1 for i in self.initial_products}:
                    return state
            self.setup_failures+=1
        raise RuntimeError('Could not establish verified starting cart: '+str(self.initial_products))

    def legal(self,s):
        rows=s['rows']
        actions=[AIDX['cart']]
        for i,q in rows.items():
            if q<4:actions.append(AIDX['inc:'+str(i)])
            if q>1:actions.append(AIDX['dec:'+str(i)])
            actions.append(AIDX['remove:'+str(i)])
        if len(rows)<4:
            actions.extend(AIDX['visit:'+str(i)] for i in range(len(PRODUCTS)) if i not in rows)
        return actions

    def step(self,s,action):
        name=ACTIONS[action][0]
        if name.startswith('visit:'):
            # One user-level add-product workflow: navigate, add, return to cart.
            self.composite_operations+=1
            for child in (action,AIDX['add'],AIDX['cart']):
                s,terminal,bugs,lines=super().step(s,child)
                if terminal:return s,terminal,[],0
            return s,False,bugs,lines
        return super().step(s,action)


def job(t):
    m,s=t;env=CartWorkload(s)
    r=explore(env,m,s,BUDGET,episode_steps=20)
    r.update(profile='spree_seeded_cart',initial_products=env.initial_products,errors=env.errors,
             setup_operations=env.setup_operations,setup_failures=env.setup_failures,composite_operations=env.composite_operations,primitive_workflows=env.ops)
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=5);args=p.parse_args()
    for f,d in json.loads((HERE/'frozen_spree_cart.json').read_text(encoding='utf-8')).items():
        assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==d,f
    path=HERE/'spree_cart_runs.jsonl'
    existing=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done={(r['method'],r['seed']) for r in existing}
    jobs=[(m,s) for s in SEEDS for m in METHODS if (m,s) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,path.open('a',encoding='utf-8') as out:
        futures=[pool.submit(job,t) for t in jobs]
        for i,f in enumerate(as_completed(futures),1):
            r=f.result();out.write(json.dumps(r,ensure_ascii=False)+'\n');out.flush()
            print(f'{i}/{len(jobs)} {r["method"]} {r["seed"]} AUC={r["bug_auc"]:.3f} bugs={r["bugs"]} errors={len(r["errors"])} time={r["wall_sec"]:.1f}',flush=True)

if __name__=='__main__':main()
