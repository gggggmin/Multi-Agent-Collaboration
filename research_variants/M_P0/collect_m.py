from common_m import *
from concurrent.futures import ThreadPoolExecutor
PROMPT="""Repair both Playwright checks for a local Spree demo storefront. Return only JSON {"checks":[{"selector":"CSS","read":"text","assert":"exact","expected":"..."}]} with exactly two checks in required order. Use Playwright CSS including :has, :has-text or :text-is as needed. Optional zero-based index. Select exactly the intended field. Other products may move or have identical quantities or prices. Do not relax assertions. Money expected is decimal USD string without $, quantity is a text string, enabled is boolean. Scope is main except quantity uses [role="dialog"]. Inventory rows: tag.classes, visible text or product href or aria-label, parent, grandparent. Do not return executable code."""
def collect(j):
    out=HERE/'patches'/(j['id']+'.json')
    if out.exists():
        assert read(out)['hash']==digest(j)
        return
    request={k:j[k] for k in ['route','family','broken','inventory']}
    request.update(target=j['product']['name'],target_slug=j['product']['slug'],
                    requirements=[dict(field=f,read=c['read'],expected=c['expected']) for f,c in zip(j['fields'],j['gold'])])
    reply=ask('repair',PROMPT,request,600)
    result=reply['result']
    checks=result.get('checks') if isinstance(result,dict) else None
    save(out,dict(id=j['id'],hash=digest(j),request_id=reply['request_id'],model=reply['model'],patch=checks,tokens=reply['usage']['total_tokens']))
    print(j['id'],flush=True)
if __name__=='__main__':
    jobs=[read(f) for f in sorted((HERE/'fixtures').glob('*.json'))]
    assert len(jobs)==60==len(set(digest([j['route'],j['items'],j['broken']]) for j in jobs))
    manifest={j['id']:digest(j) for j in jobs}
    if (HERE/'frozen.json').exists():assert read(HERE/'frozen.json')==manifest
    else:save(HERE/'frozen.json',manifest)
    with ThreadPoolExecutor(4) as pool:list(pool.map(collect,jobs))
