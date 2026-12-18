"""Prepare isolated Spree fixtures and verify both preconditions before model collection."""
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from decimal import Decimal
from playwright.sync_api import sync_playwright
from run_spree_live import navigate, launch, frozen_page
from spree_live_gate import money

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"study_complex"
SECTIONS=("category","detail","basket","drawer")
CATEGORIES=("kitchen/coffee-machines","kitchen/air-fryers","kitchen/blenders","kitchen/kettles",
            "kitchen/toasters","kitchen/food-processors","air-and-climate/air-purifiers",
            "air-and-climate/humidifiers","air-and-climate/fans","garment-care/steam-generators",
            "garment-care/handheld-steamers","garment-care/irons","floor-care/cordless-vacuums",
            "floor-care/upright-vacuums","floor-care/robot-vacuums","personal-care/hair-dryers")

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def local_page(browser):
    context=browser.new_context(viewport={"width":1380,"height":890})
    def route_request(route):
        if urlparse(route.request.url).hostname not in {"localhost","127.0.0.1"} or route.request.resource_type in ("image","media","font"):
            route.abort()
        else:
            route.continue_()
    context.route("**/*",route_request)
    page=context.new_page()
    page.set_default_timeout(8000)
    return page

def load_products(page,idx):
    route="/c/"+CATEGORIES[idx]
    navigate(page,route)
    cards=page.locator('main a[href*="/products/"]:has(h3)')
    cards.first.wait_for()
    candidates=cards.evaluate_all("""els=>els.map(e=>({
        name:e.querySelector('h3').innerText,
        slug:new URL(e.href).pathname.split('/').pop(),
        price:[...e.querySelectorAll('span')].filter(s=>/^[$]/.test(s.innerText)).at(-1)?.innerText
    }))""")
    chosen=candidates[idx%len(candidates)]
    chosen["price"]=str(money(chosen["price"]))
    return chosen

def navigate_case(page,job):
    for slug in job["items"]:
        navigate(page,"/products/"+slug)
        page.get_by_role("button",name="Add to Cart",exact=True).first.click(timeout=14000)
        page.get_by_role("dialog").get_by_role("link",name="Checkout",exact=True).wait_for(timeout=15000)
    if job["family"]!="drawer":
        navigate(page,job["route"])
    for selector in job["gold"].values():
        page.locator(selector).first.wait_for(timeout=12000)

def case_for(products,family,idx):
    product=products[idx]
    slug=product["slug"]
    name=product["name"]
    item_prefix=f'/us/en/products/{slug}'
    items=[]
    if family=="category":
        route="/c/"+CATEGORIES[idx]
        anchor=f'main a[href^="{item_prefix}"]:has(h3)'
        row=anchor
        title=anchor+" h3"
        price=anchor+" span.font-semibold"
    elif family=="detail":
        route="/products/"+slug
        row="main h1"
        title="main h1"
        price="main span.text-3xl.font-bold"
    else:
        other=products[(idx+(3 if family=="basket" else 7))%len(products)]
        items=[slug,other["slug"]]
        if idx%2:items.reverse()
        if family=="basket":
            route="/cart"
            row=f'main div.p-6.flex:has(button[aria-label={json.dumps("Remove "+name,ensure_ascii=False)}])'
            title=row+" h3"
            price=row+" p.font-semibold"
        else:
            route="/products/"+items[-1]
            row=f'[role="dialog"] li:has(a[href="{item_prefix}"])'
            title=row+" a.font-medium"
            price=row+" div.text-sm.font-medium span.text-gray-900"
    category=["locator","assertion","data","locator"][idx%4]
    variant = idx % 4
    broken=[
        {"selector":(title if variant==1 else "main h2.old-title" if variant==0 else
                     '[role="dialog"] li:first-child a' if family=="drawer" else "main h3:nth-of-type(2)"),
         "read":"text","assert":"exact","expected":name if variant==0 else name+" (previous model)"},
        {"selector":price if variant in (1,2) else "main span.amount" if variant==0 else "main p",
         "read":"money","assert":"exact","expected":str(Decimal(product["price"])+Decimal("2.51"))}
    ]
    return dict(id=f"{family}-{idx+1:02}",block=idx,family=family,route=route,items=items,
                product=product,row=row,gold=dict(name=title,price=price),broken=broken,
                diagnosis={"category":category,"locator_type":"css"},source=json.dumps(broken,sort_keys=True))

def public_inventory(page,job):
    # Allow-list only structural fields. Omit image URLs, internal cart ids and tokens.
    scope='[role="dialog"]' if job["family"]=="drawer" else "main"
    return page.locator(scope).first.evaluate("""root=>{
      const short=e=>e.localName+'.'+[...e.classList].filter(c=>/^[a-zA-Z0-9-]+$/.test(c)).slice(0,3).join('.');
      return [...root.querySelectorAll('a,h1,h2,h3,p,span,img,button[aria-label]')].filter(e=>{
        if(!e.getClientRects().length)return false;
        if(e.localName==='img')return !!e.alt;
        if(e.localName==='a')return !!e.getAttribute('href')?.includes('/products/');
        return e.matches('h1,h2,h3,button[aria-label]')||((e.children.length===0)&&/^[$]/.test(e.innerText));
      }).slice(0,32).map(e=>[short(e),e.localName==='img'?e.alt:e.localName==='a'?e.getAttribute('href').split('?')[0]:
           e.localName==='button'?e.getAttribute('aria-label'):e.innerText.slice(0,85),
           short(e.parentElement),short(e.parentElement.parentElement)])
    }""")

def batch(worker,phase,products=None,only=None):
    with sync_playwright() as engine:
        browser=launch(engine)
        work=list(range(len(CATEGORIES))) if phase=="products" else [(family,i) for i in range(len(CATEGORIES)) for family in SECTIONS]
        if only and phase!="products":
            work=[(family,i) for family,i in work if only in (family,f"{family}-{i+1:02}")]
        for unit in work[worker::3]:
            job=case_for(products,*unit) if products else None
            key=job["id"] if job else f"item-{unit:02}"
            if phase=="measured" and not (DATA/"replies"/(key+".json")).is_file():
                continue
            destination=DATA/phase/(key+".json")
            if destination.exists():
                continue
            for attempt in range(2):
                page=local_page(browser)
                try:
                    if phase=="products":
                        result=load_products(page,unit)
                    elif phase=="fixtures":
                        from g_guard import execute, checks_of_reference
                        navigate_case(page,job)
                        gold=execute(page,checks_of_reference(job))
                        broken=execute(page,job["broken"])
                        if gold is not True or broken is True:
                            raise ValueError(f"control={gold}, injected={broken}, actual="+str([page.locator(s).all_inner_texts() for s in job["gold"].values()]))
                        result=dict(**job,inventory=public_inventory(page,job),healthy=gold,failed=True)
                    else:
                        from g_guard import measure
                        job=read(DATA/"fixtures"/(key+".json"))
                        reply=read(DATA/"replies"/(key+".json"))
                        assert reply["fixture_hash"]==digest(job)
                        navigate_case(page,job)
                        result=measure(page,job,reply,browser.version)
                    save(destination,result)
                    print(phase,key,"ok",flush=True)
                    break
                except Exception as exc:
                    print(key,"attempt",attempt+1,type(exc).__name__,str(exc).splitlines()[0][:270],flush=True)
                finally:
                    page.context.close()
        browser.close()

def run(phase,only=None):
    products=None
    if phase!="products":
        products=[read(DATA/"products"/f"item-{i:02}.json") for i in range(16)]
        assert len({x["slug"] for x in products})==16
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(batch,i,phase,products,only) for i in range(3)]
        for item in jobs:item.result()
    print("completed",phase,len(list((DATA/phase).glob("*.json"))))

if __name__=="__main__":
    import sys
    assert sys.argv[1] in ("products","fixtures","measured")
    run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
