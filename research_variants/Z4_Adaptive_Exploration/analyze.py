"""Recompute paired metrics on frozen data, using seed-cluster bootstrap across profiles."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent


def analyze(file):
    path=HERE/file
    if not path.exists():return None
    rows=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    methods=sorted({r['method'] for r in rows})
    by={(r['profile'],r['seed'],r['method']):r for r in rows}
    summary={}
    for m in methods:
        rs=[r for r in rows if r['method']==m]
        summary[m]=dict(n=len(rs),auc=float(np.mean([r['bug_auc'] for r in rs])),bugs=float(np.mean([r['bugs'] for r in rs])),lines=float(np.mean([r['lines'] for r in rs])),return_pct=float(np.mean([100*r['return_steps']/r['budget'] for r in rs])),wall_sec=float(np.mean([r['wall_sec'] for r in rs])),error_pct=100*sum(len(r.get('errors',[])) for r in rs)/sum(r['budget'] for r in rs),covered=sorted({b for r in rs for b in r['bugs_found']}))
        summary[m]['profiles']={p:dict(auc=float(np.mean([r['bug_auc'] for r in rs if r['profile']==p])),bugs=float(np.mean([r['bugs'] for r in rs if r['profile']==p]))) for p in sorted({r['profile'] for r in rs})}
    comparisons={}
    for a in methods:
        for b in ('bfs','count','count_adaptive','z3','no_adaptive','no_interaction','no_window'):
            if a==b or b not in methods:continue
            keys=sorted({(p,s) for p,s,m in by if m==a and (p,s,b) in by})
            if not keys:continue
            rng=np.random.default_rng(20261218)
            out={}
            for metric in ('bug_auc','bugs','lines','return_steps','wall_sec'):
                ds=np.asarray([by[p,s,a][metric]-by[p,s,b][metric] for p,s in keys])
                seeds=sorted({s for p,s in keys})
                clusters=np.asarray([np.mean([d for (p,s),d in zip(keys,ds) if s==seed]) for seed in seeds])
                ix=rng.integers(len(seeds),size=(10000,len(seeds)))
                ci=np.percentile(clusters[ix].mean(axis=1),[2.5,97.5])
                out[metric]=dict(mean=float(ds.mean()),ci95=ci.tolist(),wins=int((ds>0).sum()),ties=int((ds==0).sum()),losses=int((ds<0).sum()),seed_clusters=len(seeds))
            comparisons[f'{a}_vs_{b}']=out
    return dict(summary=summary,comparisons=comparisons)

if __name__=='__main__':
    out={k:analyze(f'{k}_runs.jsonl') for k in ('flask','spree','spree_cart')}
    (HERE/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    for k,v in out.items():
        if v is None:continue
        print(k)
        for m,r in v['summary'].items(): print(m,r['n'],round(r['auc'],3),round(r['bugs'],2),round(r['return_pct'],1),round(r['error_pct'],1))

