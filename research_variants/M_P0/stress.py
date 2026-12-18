"""Supplementary 36 new three-product carts, two business assertions per script."""
from common_m import *
from store import products,local_page,navigate,launch,sync_playwright,inventory,execute,ThreadPoolExecutor
from guard_m import measure
from copy import deepcopy
import random
D=HERE/'stress'
def plans():
    pool=products()
    old=[read(p)['product'] for p in sorted((K/'study_complex/fixtures').glob('detail*.json'))]
    pool.extend([dict(p,price='$'+p['price']) for p in old])
    rng=random.Random(57194)
    rng.shuffle(pool)
    result=[]
    for i in range(36):
        family=['page3','drawer3'][i%2]
        product=pool[i%30]
        slug=product['slug']
        others=rng.sample([p for p in pool if p['slug']!=slug],2)
        position=(i//2)%3
        items=[p['slug'] for p in others]
        items.insert(position,slug)
        amount={'professional-garment-steamer':'100.00','bagless-upright-vacuum':'150.00'}.get(slug,product['price'].lstrip('$'))
        def anchor(p):
            if family=='page3':
                return 'main div.p-6.flex:has(button[aria-label='+json.dumps("Remove "+p['name'])+'])'
            return f'[role="dialog"] li:has(a[href="/us/en/products/{p["slug"]}"])'
        row=anchor(product)
        price=' p.font-semibold' if family=='page3' else ' div.text-sm.font-medium span.text-gray-900'
        if family=='drawer3' and slug in ('professional-garment-steamer','bagless-upright-vacuum'):
            price=' div.text-sm.font-medium span.text-red-600'
        qty=' button[aria-label="Decrease quantity"] + span'
        gold=[{'selector':row+price,'read':'money','assert':'exact','expected':amount},
              {'selector':row+qty,'read':'text','assert':'exact','expected':'1'}]
        broken=deepcopy(gold)
        for k,c in enumerate(broken):
            # Crossed item, stale classes or ambiguous position. No oracle selector in faulty source.
            if i//6%3==0:
                c['selector']=('main .cart-line' if family=='page3' else '[role="dialog"] li')+f':nth-child({(position+1)%3+1}) '+['.amount','.count'][k]
            elif i//6%3==1:
                c['selector']=('main div.flex' if family=='page3' else '[role="dialog"] li')+[' p',' span'][k]
                c['index']=(position+1)%3
            else:
                c['selector']='[data-sku="'+others[k]['slug']+'"] '+['.amount','.quantity'][k]
            c['expected']=['0.02','5'][k]
        result.append(dict(id=f'x{i:02}_{family}',block=i//2,family=family,level=4,product=product,items=items,
            route='/cart' if family=='page3' else '/products/'+items[-1],fields=['target item row price','target item row quantity'],
            gold=gold,row=row,broken=broken,contract='购物车三商品的指定行金额与数量，排除其他商品',
            diagnosis={'category':['locator','data','locator'][i//6%3],'locator_type':'css'}))
    assert len({tuple(sorted(j['items'])) for j in result})==36
    return result
def open_live(pg,j):
    for slug in j['items']:
        navigate(pg,'/products/'+slug)
        pg.get_by_role('button',name='Add to Cart',exact=True).first.click(timeout=16000)
        pg.get_by_role('dialog').get_by_role('link',name='Checkout',exact=True).wait_for(timeout=16000)
    if j['family']=='page3':navigate(pg,'/cart')
    pg.locator(j['row']).first.wait_for(timeout=10000)
    scope='main' if j['family']=='page3' else '[role="dialog"]'
    assert pg.locator(scope+' button[aria-label^="Remove "]').count()==3
    assert execute(pg,j['gold']) is True,(j['id'],pg.locator(j['row']).first.inner_text())
    assert execute(pg,j['broken']) is False
    return pg.locator(scope).first.evaluate(r"""r=>[...r.querySelectorAll('h3,a,button,p,span')].filter(e=>e.getClientRects().length&&
        (e.matches('button[aria-label],h3') || (e.localName==='a'&&/^\/us\/en\/products\/[\w-]+$/.test(e.getAttribute('href')||'')) ||
        (/^(\d+|\$[0-9.,]+)$/.test(e.innerText)))).map(e=>[e.localName,[...e.classList].slice(0,2).join('.'),
        e.localName==='a'?e.getAttribute('href'):e.getAttribute('aria-label')||e.innerText.slice(0,90)])""")
PROMPT="""Repair a test of one designated product in a three-product shopping cart. Only a flat list of visible elements is available [tag,first two classes,label or product link or text]. Other products can change positions or have the same quantity. Return JSON {"checks":[{"selector":"CSS","read":"money","assert":"exact","expected":"decimal USD string"},{"selector":"CSS","read":"text","assert":"exact","expected":"quantity string"}]}. Use Playwright CSS only, optional zero-based index. Scope is main on page3 and [role="dialog"] on drawer3. No Python or JS."""
def worker(w):
    with sync_playwright() as p:
        b=launch(p)
        for j in plans()[w::3]:
            key=j['id']
            dest=D/'measured'/(key+'.json')
            if dest.exists():continue
            for n in range(2):
                pg=local_page(b)
                try:
                    inv=open_live(pg,j)
                    j.update(inventory=inv,precheck=dict(reference=True,broken=False))
                    path=D/'fixtures'/dest.name
                    if path.exists():
                        prev=read(path)
                        assert all(j[k]==prev[k] for k in j if k!='inventory')
                        j=prev
                    else:save(path,j)
                    response=ask('stress',PROMPT,dict(family=j['family'],target=j['product']['name'],slug=j['product']['slug'],
                        price=j['gold'][0]['expected'],quantity='1',broken=j['broken'],inventory=j['inventory']),600)
                    rec=dict(id=key,hash=digest(j),request_id=response['request_id'],model=response['model'],
                        patch=(response['result'] or {}).get('checks'),tokens=response['usage']['total_tokens'])
                    save(D/'patches'/dest.name,rec)
                    save(dest,measure(pg,j,rec,b.version))
                    print(key,flush=True)
                    break
                except Exception as exc:
                    print(key,type(exc).__name__,str(exc)[:180],flush=True)
                    if n:raise
                finally:pg.context.close()
        b.close()
if __name__=='__main__':
    current=plans()
    if (D/'plan.json').exists():
        for v,w in zip(read(D/'plan.json'),current,strict=True):
            if v!=w:
                assert v['id']=='x29_drawer3'
                v['gold'][0]['selector']=v['gold'][0]['selector'].replace('text-gray-900','text-red-600')
                assert v==w
    save(D/'plan_checked.json',current)
    if 'plan' not in sys.argv:
        with ThreadPoolExecutor(3) as pool:list(pool.map(worker,range(3)))
        assert len(list((D/'measured').glob('*.json')))==36
        save(D/'frozen.json',{f.stem:digest(read(f)) for f in (D/'fixtures').glob('*.json')})
