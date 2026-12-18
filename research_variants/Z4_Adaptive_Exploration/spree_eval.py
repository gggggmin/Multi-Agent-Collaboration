"""Real Chromium exploration against isolated Spree storefront and live backend."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit
import hashlib
import json
import re
import numpy as np
from playwright.sync_api import sync_playwright
from adaptive import explore

HERE=Path(__file__).resolve().parent
BASE='http://127.0.0.1:3016/us/en'
PRODUCTS=(('digital-air-fryer-4l','Digital Air Fryer 4.2L'),('personal-blender','Personal Blender 600ml'),('electric-kettle-1-7l','Electric Kettle 1.7L'),('2-slice-toaster','2-Slice Toaster'),('drip-coffee-maker','Drip Coffee Maker 1.5L'),('high-speed-blender','High Speed Blender 2.0L'))
PAGES=('catalog','product','cart','checkout','error')
ACTIONS=[('catalog',0,0),('cart',0,1),('checkout',1,0)]
ACTIONS += [('search:'+q,2,0) for q in ('Kettle','Coffee','Toaster')]
ACTIONS += [('visit:'+str(i),3,i/len(PRODUCTS)) for i in range(len(PRODUCTS))]
ACTIONS += [('add',4,0)]
for i in range(len(PRODUCTS)):
    ACTIONS += [('inc:'+str(i),5,0.67),('dec:'+str(i),6,0.33),('remove:'+str(i),7,1)]
AIDX={a[0]:i for i,a in enumerate(ACTIONS)}
SEEDS=(8401,8402,8403,8404,8405)
METHODS=('bfs','count','count_adaptive','z3','full','no_window','action_only')
BUDGET=120


def money(t):
    return int(Decimal(re.sub(r'[^0-9.-]','',t))*100)


class SpreeEnvironment:
    def __init__(self):
        self.action_features=np.zeros((len(ACTIONS),9))
        for i, (_,cat,param) in enumerate(ACTIONS):
            self.action_features[i,cat]=1
            self.action_features[i,-1]=param
        self.ctx=None
        self.errors=[]
        self.ops=0

    def start(self):
        self.engine=sync_playwright().start()
        self.browser=self.engine.chromium.launch(channel='msedge',args=['--disable-background-networking'])

    def close(self):
        if self.ctx:
            self.ctx.close()
        self.browser.close()
        self.engine.stop()

    def reset(self):
        if self.ctx:
            self.ctx.close()
        self.ctx=self.browser.new_context(viewport={'width':1280,'height':820})
        def route(req):
            u=urlsplit(req.request.url)
            if u.hostname not in ('127.0.0.1','localhost') or req.request.resource_type in ('image','font','media'):
                req.abort()
            else:
                req.continue_()
        self.ctx.route('**/*',route)
        self.page=self.ctx.new_page()
        self.page.set_default_timeout(12000)
        self.goto('/products')
        return dict(page='catalog',product=-1,rows={},subtotal=None)

    def goto(self,path):
        r=self.page.goto(BASE+path,wait_until='domcontentloaded',timeout=45000)
        if not r or r.status>=400:
            raise RuntimeError(f'Navigation {path}: {r.status if r else None}')
        self.page.locator('main').first.wait_for(timeout=20000)
        self.page.locator('[data-z4-provider-ready="1"]').wait_for(state='attached',timeout=20000)

    def state(self,s):
        rows=s['rows']
        return (s['page'],s['product'],tuple(sorted((k,min(v,4)) for k,v in rows.items())))

    def features(self,s):
        rows=s['rows']
        return [float(s['page']==p) for p in PAGES]+[float(bool(rows)),min(len(rows)/3,1),min(sum(rows.values())/6,1),float(any(v>=2 for v in rows.values())),float(len(rows)>=2)]

    def legal(self,s):
        if s['page']=='error':
            return [AIDX['catalog']]
        a=[AIDX['catalog'],AIDX['cart']]+[AIDX['visit:'+str(i)] for i in range(len(PRODUCTS))]+[AIDX['search:'+q] for q in ('Kettle','Coffee','Toaster')]
        if s['page']=='product' and s['rows'].get(s['product'],0)<4:
            a.append(AIDX['add'])
        if s['page']=='cart':
            for i,q in s['rows'].items():
                if q<4:
                    a.append(AIDX['inc:'+str(i)])
                if q>1:
                    a.append(AIDX['dec:'+str(i)])
                a.append(AIDX['remove:'+str(i)])
            if s['rows']:
                a.append(AIDX['checkout'])
        return a

    def cart_rows(self):
        ready=self.page.locator('[data-z4-ready="1"][data-z4-updating="0"]')
        ready.wait_for(timeout=20000)
        data=self.page.locator('main div.p-6.flex:has(button[aria-label^="Remove "])').evaluate_all('''els=>els.map(e=>({name:e.querySelector('h3').innerText.trim(),qty:e.querySelector('button[aria-label="Decrease quantity"] + span').innerText.trim(),price:e.querySelector('p.font-semibold').innerText.trim()}))''')
        rows={}; total=0
        for row in data:
            i=next((i for i,p in enumerate(PRODUCTS) if p[1]==row['name']),None)
            if i is None:
                raise RuntimeError('Unexpected item '+row['name'])
            rows[i]=int(row['qty']); total+=money(row['price'])*rows[i]
        sub=self.page.locator('main dt').get_by_text('Subtotal',exact=True).locator('..').locator('dd')
        value=money(sub.inner_text()) if rows else 0
        return rows,value,total

    def drawer_rows(self):
        d=self.page.get_by_role('dialog')
        d.get_by_role('button',name='Close cart').wait_for(timeout=18000)
        data=d.locator('li:has(button[aria-label^="Remove "])').evaluate_all('''els=>els.map(e=>({name:e.querySelector('button[aria-label^="Remove "]').getAttribute('aria-label').slice(7),qty:e.querySelector('button[aria-label="Decrease quantity"] + span').innerText.trim()}))''')
        rows={}
        for row in data:
            i=next((i for i,p in enumerate(PRODUCTS) if p[1]==row['name']),None)
            if i is None:
                raise RuntimeError('Unexpected drawer item '+row['name'])
            rows[i]=int(row['qty'])
        d.get_by_role('button',name='Close cart').click()
        d.wait_for(state='hidden')
        return rows

    def post_click(self,locator):
        self.page.locator('[data-z4-provider-ready="1"][data-z4-provider-updating="0"]').wait_for(state='attached')
        with self.page.expect_response(lambda r:r.request.method=='POST' and urlsplit(r.url).port==3016,timeout=15000) as info:
            locator.click()
        if not info.value.ok:
            raise RuntimeError('Spree operation HTTP '+str(info.value.status))
        # A browser action may complete asynchronously. Wait for the post response and stable UI.
        self.page.locator('[data-z4-provider-updating="0"]').wait_for(state='attached',timeout=18000)
        self.page.wait_for_timeout(200)

    def step(self,s,action):
        name=ACTIONS[action][0]; self.ops+=1
        nxt=dict(s); defects=[]
        try:
            if name=='catalog' or name.startswith('search:'):
                from urllib.parse import quote
                self.goto('/products'+('?q='+quote(name.split(':',1)[1]) if name.startswith('search:') else ''))
                nxt.update(page='catalog',product=-1)
            elif name.startswith('visit:'):
                i=int(name.split(':')[1]);self.goto('/products/'+PRODUCTS[i][0])
                self.page.get_by_role('button',name='Add to Cart',exact=True).first.wait_for(timeout=20000)
                nxt.update(page='product',product=i)
            elif name=='add':
                self.post_click(self.page.get_by_role('button',name='Add to Cart',exact=True).first)
                self.page.get_by_role('dialog').get_by_role('button',name='Remove '+PRODUCTS[s['product']][1],exact=True).wait_for(timeout=15000)
                nxt['rows']=self.drawer_rows(); nxt['subtotal']=None
            elif name=='checkout':
                # Preview checkout only. No identity, address, payment or order submission.
                self.page.get_by_role('link',name='Proceed to Checkout').click()
                self.page.wait_for_url('**/checkout/**',timeout=20000)
                nxt.update(page='checkout',product=-1)
            else:
                if name=='cart':
                    self.goto('/cart')
                    nxt.update(page='cart',product=-1)
                else:
                    op,idx=name.split(':');i=int(idx)
                    row=self.page.locator('main div.p-6.flex').filter(has=self.page.get_by_role('button',name='Remove '+PRODUCTS[i][1],exact=True))
                    button={'inc':'Increase quantity','dec':'Decrease quantity','remove':'Remove '+PRODUCTS[i][1]}[op]
                    self.post_click(row.get_by_role('button',name=button,exact=True))
                observed,subtotal,expected_subtotal=self.cart_rows()
                if subtotal!=expected_subtotal:
                    defects.append('subtotal_conservation')
                if name!='cart':
                    expected=dict(s['rows'])
                    if op=='remove':
                        expected.pop(i)
                    else:
                        expected[i]+=1 if op=='inc' else -1
                    if expected!=observed:
                        # Compare complete observed cart against the user-requested operation.
                        defects.append({'inc':'increment_delta','dec':'decrement_delta','remove':'wrong_item_removed'}[op])
                nxt.update(rows=observed,subtotal=subtotal)
            return nxt,False,defects,0
        except Exception as e:
            self.errors.append(dict(step=self.ops,action=name,reason=str(e)[:350]))
            return dict(page='error',product=-1,rows={}),True,[],0

    def lines(self):
        return 0


def job(args):
    method,seed,budget=args
    env=SpreeEnvironment()
    row=explore(env,method,seed,budget,episode_steps=20)
    row.update(errors=env.errors,profile='spree_cart_catalog')
    return row


def smoke():
    env=SpreeEnvironment();env.start()
    try:
        s=env.reset(); found=set()
        sequence=['visit:0','add','visit:1','add','cart','inc:0','inc:1','inc:0','remove:1','visit:2','add','visit:3','add','cart','inc:2','inc:3','dec:2']
        for name in sequence:
            s,terminal,bugs,_=env.step(s,AIDX[name]);found.update(bugs)
            print(name,s,bugs,flush=True)
            if terminal:
                raise RuntimeError(env.errors[-1])
        print('SMOKE defects:',sorted(found),flush=True)
        assert found=={'subtotal_conservation','increment_delta','decrement_delta','wrong_item_removed'},found
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    if args.smoke:
        smoke();return
    for name,digest in json.loads((HERE/'frozen_spree.json').read_text(encoding='utf-8')).items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    path=HERE/'spree_runs.jsonl'
    existing=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done={(r['method'],r['seed']) for r in existing}
    jobs=[(m,s,BUDGET) for s in SEEDS for m in METHODS if (m,s) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,path.open('a',encoding='utf-8') as out:
        futures=[pool.submit(job,t) for t in jobs]
        for i,f in enumerate(as_completed(futures),1):
            r=f.result();out.write(json.dumps(r,ensure_ascii=False)+'\n');out.flush()
            print(f'{i}/{len(jobs)} {r["method"]} {r["seed"]} AUC={r["bug_auc"]:.3f} bugs={r["bugs"]} errors={len(r["errors"])} time={r["wall_sec"]:.1f}',flush=True)

if __name__=='__main__':main()
