"""Prepare fresh product blocks and match every fault against clean and broken checks."""
from common_m import *
from g_fixtures import local_page,launch,navigate,sync_playwright
from g_guard import execute
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from copy import deepcopy
FAMILIES=['search','purchase','quantity','summary']
DESCRIPTIONS=['搜索结果的标题及指定商品卡片的商品名','商品详情的商品名和加入购物车按钮应可用',
              '购物车侧栏指定商品的商品名和数量','购物车订单小计金额与总计金额']
def products():
    old={read(path)['product']['slug'] for path in (K/'study_complex/fixtures').glob('*.json')}
    products=[p for f in sorted((HERE/'catalog').glob('*.json')) for p in read(f)['items'] if p['slug'] not in old]
    assert len(products)==len(set(p['slug'] for p in products))==15
    return products
def assignment(i,fam):
    pool=products()
    target=pool[i]
    slug,name=target['slug'],target['name']
    idx=FAMILIES.index(fam)
    level=(i+idx)%3
    items=[]
    path='/products/'+slug
    row=None
    if fam=='search':
        word=max((w for w in name.split() if w.isalpha()),key=len)
        path='/products?q='+quote(word)
        row=f'main a[href^="/us/en/products/{slug}"]:has(h3)'
        fields=[('search heading','main h1','text',f'Search results for "{word}"'),('target card title',row+' h3','text',name)]
    elif fam=='purchase':
        fields=[('product title','main h1','text',name),('Add to Cart button','main button:text-is("Add to Cart"):visible','enabled',True)]
    else:
        other=pool[(i+(4 if fam=='quantity' else 7))%15]
        items=[slug,other['slug']]
        if i%2:items.reverse()
        if fam=='quantity':
            path='/products/'+items[-1]
            row=f'[role="dialog"] li:has(a[href="/us/en/products/{slug}"])'
            fields=[('target row title',row+' a.font-medium','text',name),
                    ('target row quantity',row+' button[aria-label="Decrease quantity"] + span','text','1')]
        else:
            path='/cart'
            # Cart line prices verified separately before any requests for repairs.
            overrides={'professional-garment-steamer':'100.00','bagless-upright-vacuum':'150.00'}
            total=str(sum(Decimal(overrides.get(p['slug'],p['price'][1:])) for p in (target,other)))
            fields=[('order subtotal','main dt:text-is("Subtotal") + dd','money',total),
                    ('order total','main dt:text-is("Total") + dd','money',total)]
    gold=[{'selector':s,'read':r,'assert':'exact','expected':e} for label,s,r,e in fields]
    broken=deepcopy(gold)
    if level==0:
        broken[0]['selector']='main .retired-heading'
    if level==1:
        broken[1]['selector']='main .retired-amount'
        broken[1]['expected']={'text':'legacy','enabled':False,'money':'0.01'}[fields[1][2]]
    if level==2:
        alt={'summary':['main dd.font-bold','main dd.text-gray-900'],'purchase':['main h2','main button'],
             'quantity':['[role="dialog"] li a','[role="dialog"] span'],'search':['main h2','main h3']}[fam]
        for k,c in enumerate(broken):
            c.update(selector=alt[k],index=0,expected={'text':'obsolete result','money':'0.01','enabled':False}[c['read']])
    return dict(id=f'm{i:02}_{fam}',family=fam,block=i,level=level+1,route=path,items=items,
                product=target,row=row,fields=[f[0] for f in fields],contract=DESCRIPTIONS[idx],
                gold=gold,broken=broken,diagnosis=dict(category=['locator','locator','data'][level],locator_type='css'))
def open_page(page,j):
    for slug in j['items']:
        navigate(page,'/products/'+slug)
        page.get_by_role('button',name='Add to Cart',exact=True).first.click(timeout=18000)
        page.get_by_role('dialog').get_by_role('link',name='Checkout',exact=True).wait_for(timeout=18000)
    if j['family']!='quantity':
        navigate(page,j['route'])
    for c in j['gold']:
        page.locator(c['selector']).first.wait_for(timeout=9000)
    if j['family']=='purchase':
        page.locator(j['gold'][1]['selector']).first.wait_for(state='visible')
    if j['family']=='summary':
        from spree_live_gate import money
        lines=page.locator('main p.font-semibold').all_inner_texts()
        assert len(lines)==2 and sum(map(money,lines))==Decimal(j['gold'][0]['expected']),lines
    assert execute(page,j['gold']) is True, ('reference',page.locator('main dd,main p.font-semibold,main h3').all_inner_texts())
    assert execute(page,j['broken']) is False, 'broken'
def inventory(page,j):
    scope='[role="dialog"]' if j['family']=='quantity' else 'main'
    return page.locator(scope).first.evaluate(r"""r=>{
      const brief=e=>e.localName+'.'+[...e.classList].filter(c=>/^[a-zA-Z0-9-]+$/.test(c)).slice(0,3).join('.');
      const link=e=>(e.getAttribute('href')||'').split('?')[0];
      return [...r.querySelectorAll('h1,h2,h3,a,button,dt,dd,span')].filter(e=>e.getClientRects().length &&
       (e.localName!=='a'||/^\/us\/en\/products\/[\w-]+$/.test(link(e)))&&
       (e.localName!=='span'||/^\d+$/.test(e.innerText))).slice(0,70).map(e=>[brief(e),
       e.localName==='a'?link(e):e.getAttribute('aria-label')||e.innerText.slice(0,80),
       brief(e.parentElement),brief(e.parentElement.parentElement)])
    }""")
def worker(w,phase):
    with sync_playwright() as p:
        b=launch(p)
        for i,f in [(i,f) for i in range(15) for f in FAMILIES][w::3]:
            j=assignment(i,f)
            key=j['id']
            dest=HERE/phase/(key+'.json')
            if dest.exists():continue
            for attempt in range(2):
                pg=local_page(b)
                try:
                    open_page(pg,j)
                    if phase=='fixtures':
                        j.update(inventory=inventory(pg,j),precheck=dict(reference=True,broken=False))
                        save(dest,j)
                    else:
                        from guard_m import measure
                        job=read(HERE/'fixtures'/dest.name)
                        assert all(job[k]==v for k,v in j.items())
                        response=read(HERE/'patches'/dest.name)
                        assert response['hash']==digest(job)
                        save(dest,measure(pg,job,response,b.version))
                    print(key,phase,flush=True)
                    break
                except Exception as e:
                    print(key,type(e).__name__,str(e).split('\n')[0][:110],flush=True)
                    if attempt:
                        import traceback
                        traceback.print_exc(limit=2)
                        print('diagnostic',pg.locator('main h1').all_inner_texts(),flush=True)
                finally: pg.context.close()
        b.close()
if __name__=='__main__':
    phase=sys.argv[1]
    assert phase in ('fixtures','measured')
    with ThreadPoolExecutor(3) as pool: list(pool.map(lambda w:worker(w,phase),range(3)))
    assert len(list((HERE/phase).glob('*.json')))==60
