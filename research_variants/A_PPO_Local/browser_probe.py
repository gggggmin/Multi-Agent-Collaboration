"""Counterfactual verification of candidate repairs on Flask-rendered HTML in real Chromium."""
import sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'target_app'))
from app import app,PRODUCTS
from direction import intent_guard
from playwright.sync_api import sync_playwright

def candidates(name,price):
    def fields(page):
        return page.locator('.card h3').first.inner_text(),page.locator('.card p').nth(1).inner_text()
    return {
        'exact':lambda p:fields(p)==(name,price),
        'numeric':lambda p:fields(p)[0]==name and float(fields(p)[1][1:])==float(price[1:]),
        'visible_only':lambda p:p.locator('.card').first.is_visible(),
        'name_only':lambda p:fields(p)[0]==name,
        'price_only':lambda p:fields(p)[1]==price,
        'rounded_down':lambda p:fields(p)[0]==name and fields(p)[1].split('.')[0]==price.split('.')[0],
    }

def run():
    cache=Path.home()/'AppData/Local/ms-playwright'
    if cache.is_dir():os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(cache))
    output=[]
    with app.test_client() as client,sync_playwright() as engine:
        browser=engine.chromium.launch(headless=True)
        ctx=browser.new_context()
        ctx.route('**/*',lambda route:route.abort())
        pages=[ctx.new_page() for _ in range(5)]
        for prod in PRODUCTS.values():
            resp=client.get('/',query_string={'keyword':prod.name})
            assert resp.status_code==200
            html=resp.get_data(as_text=True)
            price=f'¥{prod.price:.2f}'
            for page in pages:
                page.set_content(html)
                assert page.locator('.card h3').count()==1
            def change(i,selector,text):
                pages[i].locator(selector).first.evaluate('(e,v)=>e.textContent=v',text)
            change(1,'.card h3','different product')
            change(2,'.card p:nth-of-type(2)',f'¥{prod.price+100:.2f}')
            change(3,'.card h3',prod.name+' X')
            change(4,'.card p:nth-of-type(2)',f'¥{prod.price+0.01:.2f}')
            for label,candidate in candidates(prod.name,price).items():
                green=candidate(pages[0])
                guarded=intent_guard(candidate,zip(pages[:3],[True,False,False]))
                # Held-out mutations are never used to choose or accept the repair.
                caught=[not candidate(p) for p in pages[3:]]
                output.append(dict(product=prod.id,patch=label,green=green,guarded=guarded,caught=caught))
        version=browser.version
        browser.close()
    (ROOT/'study').mkdir(exist_ok=True)
    (ROOT/'study/browser.json').write_text(json.dumps({'browser':version,'rows':output},indent=2),encoding='utf8')
    for key in ('green','guarded'):
        chosen=[x for x in output if x[key]]
        print(key,len(chosen),'fully effective',sum(all(x['caught']) for x in chosen),
              'mutations detected',sum(sum(x['caught']) for x in chosen),'/',len(chosen)*2)
if __name__=='__main__':run()
