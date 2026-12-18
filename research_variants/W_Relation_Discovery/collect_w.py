"""Capture Spree browser workflows and separate valid changes and source mutations."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0,str(VARIANTS/"V_Cross_Step_Relations"))
from collect_cart import PRODUCTS, add_product, change, launch, local_page, navigate, read, save, snapshot, sync_playwright
from playwright.sync_api import expect

ORIGIN = "http://127.0.0.1:3014"
BASE = ORIGIN + "/us/en"
CARD = 'main a[href*="/products/"]:has(h3)'
CATEGORIES = ("kitchen/air-fryers","kitchen/blenders","kitchen/kettles","kitchen/toasters",
              "air-and-climate/fans","air-and-climate/air-purifiers","air-and-climate/humidifiers",
              "personal-care/hair-dryers")
FAMILIES = ("sort", "detail", "handoff")
BENIGN = {"sort":("w-valid-format","w-valid-ties","w-valid-reprice"),
          "detail":("w-valid-format","w-valid-reprice"),
          "handoff":("w-valid-checkout-format","w-valid-checkout-reorder","w-checkout-discount")}
DEV = {"sort":("w-sort-rotate","w-sort-price-shift"),"detail":("w-detail-price","w-detail-title"),
       "handoff":("summary-double-total","summary-missing-row")}
TEST = {"sort":("w-sort-exchange","w-sort-duplicate","w-sort-drop"),
        "detail":("w-detail-joint","w-detail-missing-breadcrumb","w-detail-wrong-category"),
        "handoff":("w-checkout-overcharge","w-checkout-shuffle-amount","w-checkout-quantity-transfer",
                   "w-checkout-detached-subtotal")}


def plan():
    return [dict(id=f"{family}_{i}", family=family, split="development" if i<2 else "holdout",
                 category=CATEGORIES[i], products=[PRODUCTS[i],PRODUCTS[(i+3)%8]], index=i)
            for family in FAMILIES for i in range(8)]


def money(text):
    clean = text.strip().replace("USD","").replace("$","").replace(",","").replace("−","-").strip()
    return int(Decimal(clean)*100)


def visit(page, url, mode):
    page.set_extra_http_headers({"x-local-study-fault":mode} if mode else {})
    outcome=page.goto(url,wait_until="domcontentloaded",timeout=90000)
    assert outcome and outcome.ok


def listing(page,url,mode):
    visit(page,url,mode)
    cards=page.locator(CARD)
    cards.first.wait_for(timeout=35000)
    values=cards.evaluate_all("""cards=>cards.map(c=>({
        id: new URL(c.href).pathname.split('/').at(-1), href:c.getAttribute('href'),
        label:c.querySelector('h3').innerText, rawName:c.querySelector('h3').textContent,
        rawPrice:c.querySelector('span.font-semibold').innerText
    }))""")
    rows=[dict(id=r["id"], name=" ".join(r["label"].split()), price=money(r["rawPrice"])) for r in values]
    return rows, values


def sort_case(page,job,mode):
    path=BASE+"/c/"+job["category"]
    paired=mode in BENIGN["sort"]
    first,info1=listing(page,path+"?sort=price",mode if paired else "")
    last,info2=listing(page,path+"?sort=-price",mode)
    trace=dict(a=dict(rows=first),b=dict(rows=last),input=dict(path="/us/en/c/"+job["category"]))
    return trace,[info1,info2]


def detail_case(page,job,mode):
    path=BASE+"/c/"+job["category"]
    paired=mode in BENIGN["detail"]
    rows, raw=listing(page,path+"?sort=price",mode if paired else "")
    selected=rows[0]
    # The browser follows the card's actual link, including category context.
    href=raw[0]["href"]
    assert href.startswith("/us/en/products/")
    visit(page,ORIGIN+href,mode)
    title=page.locator("main h1").first
    title.wait_for(timeout=30000)
    price=page.locator("main span.text-3xl.font-bold").first.inner_text(timeout=20000)
    nav=page.locator("main nav[aria-label]")
    category_links=nav.locator('a[href*="/c/"]').evaluate_all("links=>links.map(a=>new URL(a.href).pathname)")
    title_text=title.inner_text()
    trace=dict(a=dict(rows=[selected]),b=dict(rows=[dict(id=urlsplit(page.url).path.split("/")[-1],
                name=" ".join(title_text.split()),price=money(price))], paths=category_links),
               input=dict(path="/us/en/c/"+job["category"]))
    return trace,[raw[0],title_text,price,category_links]


def start_handoff(page,job):
    for product in job["products"]:
        add_product(page,product)
    navigate(page,"/cart")
    change(page,job["products"][0],"Increase",2)
    cart,_=snapshot(page)
    cart["rows"]=[dict(id=r["id"],qty=r["qty"],price=r["unit"]) for r in cart["rows"]]
    link=page.get_by_role("link", name="Proceed to Checkout", exact=True).first
    path=link.get_attribute("href",timeout=16000)
    assert path.startswith("/us/en/checkout/")
    return cart,ORIGIN+path


def handoff(page,job,mode,cart,url):
    visit(page,url,mode)
    total_label=page.get_by_text("Total",exact=True).last
    total=total_label.locator("..").locator("span.font-bold").last
    expect(total).to_be_visible(timeout=30000)
    subtotal=page.get_by_text("Subtotal",exact=True).last.locator("..").locator("span").last
    discount=page.get_by_text("Discount",exact=True).last.locator("..").locator("span").last
    values=[]
    for _,name in job["products"]:
        title=page.locator("p").get_by_text(name,exact=True).last
        if title.is_visible():
            row=title.locator("../..")
            values.append((title.bounding_box()["y"],dict(id=name,qty=int(row.locator(".rounded-full").inner_text()),
                            amount=money(row.locator(":scope > div").last.inner_text()))))
    rows=[item for _,item in sorted(values,key=lambda v:v[0])]
    total_text=total.inner_text()
    seen_discount=discount.inner_text() if discount.is_visible() else "$0.00"
    trace=dict(a=cart,b=dict(rows=rows,subtotal=money(subtotal.inner_text()),
               total=money(total_text),discount=money(seen_discount)),input={})
    return trace,[total_text,seen_discount,rows]


def identity(rows,key):
    return sorted((r["id"],r[key]) for r in rows)


def healthy(trace,family):
    a,b=trace["a"],trace["b"]
    if family=="sort":
        first=[r["price"] for r in a["rows"]]
        second=[r["price"] for r in b["rows"]]
        return (first==sorted(first) and second==sorted(second,reverse=True) and
                identity(a["rows"],"price")==identity(b["rows"],"price") and len(first)>=2)
    if family=="detail":
        return (a["rows"]==b["rows"] and trace["input"]["path"] in b["paths"])
    expected=sorted((r["id"],r["qty"],r["price"]*r["qty"]) for r in a["rows"])
    actual=sorted((r["id"], r["qty"],r["amount"]) for r in b["rows"])
    return (expected==actual and a["subtotal"]==b["subtotal"] and
            b["total"]==b["subtotal"]+b["discount"])


def capture_one(page,job):
    family=job["family"]
    if family=="handoff":
        cart,url=start_handoff(page,job)
        def run(mode): return handoff(page,job,mode,cart,url)
    else:
        use=sort_case if family=="sort" else detail_case
        def run(mode): return use(page,job,mode)
    clean,raw=run("")
    assert healthy(clean,family), ("control",clean)
    benign={}
    for change_id in BENIGN[family]:
        obs, proof=run(change_id)
        assert healthy(obs,family), (change_id,obs)
        if (obs,proof)!=(clean,raw):
            benign[change_id]=obs
    faults={}
    for change_id in (DEV if job["split"]=="development" else TEST)[family]:
        obs,_=run(change_id)
        assert not healthy(obs,family), (change_id,obs)
        faults[change_id]=obs
    restored,_=run("")
    assert clean==restored
    return dict(job=job,clean=clean,benign=benign,faults=faults,benign_noop=sorted(set(BENIGN[family])-benign.keys()))


def worker(jobs):
    with sync_playwright() as engine:
        browser=launch(engine)
        for job in jobs:
            file=HERE/"observations"/f"{job['id']}.json"
            if file.exists():
                continue
            for attempt in range(3):
                page=local_page(browser)
                try:
                    record=capture_one(page,job)
                    save(file,record | {"chromium":browser.version})
                    print(job["id"],len(record["benign"]),len(record["faults"]),flush=True)
                    break
                except Exception as error:
                    print(job["id"],type(error).__name__,str(error).splitlines()[0][:900],flush=True)
                finally:
                    page.context.close()
        browser.close()


def manifest():
    return {file.relative_to(VARIANTS).as_posix():hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(VARIANTS.rglob("*")) if file.is_file() and HERE not in file.parents
            and "__pycache__" not in file.parts}


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="freeze":
        assert not (HERE/"plan.json").exists()
        save(HERE/"prior_sha256.json",manifest())
        save(HERE/"plan.json",plan())
    elif mode=="verify":
        old,current=read(HERE/"prior_sha256.json"),manifest()
        assert all(current.get(key)==digest for key,digest in old.items())
        print(len(old),"prior files verified")
    elif mode=="capture":
        jobs=read(HERE/"plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker,(jobs[i::4] for i in range(4))))
