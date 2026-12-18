"""Capture local checkout interactions and rendering variants in Chromium."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
VARIANTS=HERE.parent
sys.path.insert(0,str(VARIANTS/"V_Cross_Step_Relations"))
from collect_cart import PRODUCTS, add_product, launch, local_page, read, save, sync_playwright
from playwright.sync_api import expect

ORIGINAL="http://127.0.0.1:3001"
ISOLATED="http://127.0.0.1:3015"
FAMILIES=("contact","address","rate")
DEV={"contact":("x-contact-blank","x-contact-phone"),
     "address":("x-address-no-city","x-address-name"),"rate":("x-rate-stale","x-rate-charge")}
TEST={"contact":("x-contact-stale","x-contact-domain","x-contact-lost-street","x-contact-phone-short"),
      "address":("x-address-stale-zip","x-address-lost-apt","x-address-zip-city","x-address-phone"),
      "rate":("x-rate-wrong-totals","x-rate-quoted-price","x-rate-double","x-rate-tax")}
BENIGN={"contact":("x-good-phone","x-good-email-domain","x-good-money"),
        "address":("x-good-phone","x-good-email-domain","x-good-rate-reorder"),
        "rate":("x-good-rate-reorder","x-good-money","x-good-rate-label")}
LABELS=dict(first="first name",last="last name",street="^address$",apt="apartment",city="^city$",
            zip="zip|postal",phone="phone",country="country",state="state|province")
OBSERVED_CONTACT=("email",*(key for key in LABELS if key!="state"))
SUMMARY=("Subtotal","Shipping","Tax","Discount","Total")
OLD_ZIP="10001"


def plan():
    return [dict(id=f"{fam}_{i}",family=fam,i=i,split="development" if i<2 else "holdout",
                 product=PRODUCTS[i]) for fam in FAMILIES for i in range(8)]


def parse_money(text):
    return int(Decimal(re.sub(r"[^0-9.-]","",text.replace("−","-")))*100)


def email(value):
    name,sep,domain=value.strip().partition("@")
    return name+sep+domain.casefold()


def control(page, name):
    return (page.get_by_placeholder(re.compile("email address",re.I)).first if name=="email"
            else page.locator("#checkout-section-address").get_by_label(re.compile(LABELS[name],re.I)).first)


def methods(page):
    return page.locator("#checkout-section-shipping label").filter(has=page.locator("[role=radio]"))


def summarize(page):
    page.locator('span:visible:text-is("Total")').last.wait_for(timeout=20000)
    out={k:control(page,k).input_value(timeout=15000).strip() for k in OBSERVED_CONTACT}
    out["email"]=email(out["email"])
    out["phone"]=re.sub(r"\D","",out["phone"])
    rates=methods(page).evaluate_all("""labels=>labels.map(l=>{
      const texts=[...l.querySelectorAll('span')].filter(s=>s.children.length===0 && s.innerText.trim());
      return {id:texts.at(-2).innerText.trim(), cost:texts.at(-1).innerText.trim(),
              selected:l.querySelector('[role=radio]').getAttribute('aria-checked')==='true'};
    })""")
    out["rows"]=[dict(id=r["id"],price=parse_money(r["cost"]),selected=r["selected"]) for r in rates]
    for name in SUMMARY:
        item=page.locator(f'span:visible:text-is("{name}")').last
        text=item.locator("..").locator("span").last.inner_text() if item.is_visible() else ""
        out[name.lower()]=parse_money(text) if re.search(r"\d",text) else 0
    return out


def prepare(page,job):
    add_product(page,job["product"])
    href=page.get_by_role("dialog").get_by_role("link",name="Checkout",exact=True).get_attribute("href")
    assert href.startswith("/us/en/checkout/")
    path=urlsplit(href).path
    page.goto(ORIGINAL+path,wait_until="domcontentloaded",timeout=60000)
    prefix=job["family"]+str(job["i"])
    old=prefix+"-old@example.test"
    new=prefix+"-updated@example.test"
    values=dict(email=old,first="Test",last="Shopper",
                street=f"{120+job['i']} Example Street",apt=f"Apt {3+job['i']}",
                city="New York",zip=OLD_ZIP,phone=f"21255501{job['i']:02d}",state="New York",country="United States")
    control(page,"email").fill(old)
    control(page,"country").select_option(label=values["country"])
    for key in ("first","last","street","apt","city","zip","phone"):
        control(page,key).fill(values[key])
    control(page,"state").select_option(label=values["state"])
    page.locator("#checkout-section-shipping h2").click()
    expect(methods(page).first).to_be_visible(timeout=30000)
    # Exercise real server-backed shipping choices. Read a baseline before the intended change.
    radios=page.locator("#checkout-section-shipping [role=radio]")
    assert radios.count()>=3
    radios.first.click()
    expect(radios.first).to_have_attribute("aria-checked","true",timeout=15000)
    before=summarize(page)
    if job["family"]=="rate":
        target=1+(job["i"]%2)
        want=before["rows"][target]["id"]
        radios.nth(target).click()
        expect(radios.nth(target)).to_have_attribute("aria-checked","true",timeout=18000)
        expect(page.get_by_text("Shipping",exact=True).last.locator("..").locator("span").last).to_contain_text(
            f"{Decimal(before['rows'][target]['price'])/100:.2f}",timeout=20000)
        requested={"rate":want}
        previous=""
    elif job["family"]=="contact":
        with page.expect_response(lambda r:r.request.method=="POST" and "/checkout/" in r.url,timeout=22000):
            control(page,"email").fill(new)
            page.locator("#checkout-section-shipping h2").click()
        requested={"email":new}
        previous=old
    else:
        after_zip="10002" if job["i"]%2 else "10003"
        with page.expect_response(lambda r:r.request.method=="POST" and "/checkout/" in r.url,timeout=25000):
            control(page,"zip").fill(after_zip)
            page.locator("#checkout-section-shipping h2").click()
        requested={"zip":after_zip}
        previous=OLD_ZIP
    return path,before,requested,previous


def raw_dom(page):
    # Keep only the rendered controls needed for this task; omit cart URLs, cookies and tokens.
    return page.evaluate("""()=>{
      const nodes=[];
      const clean = (root) => {
        const copy=root.cloneNode(true), nodes=[root,...root.querySelectorAll('*')], clones=[copy,...copy.querySelectorAll('*')];
        for(let i=0;i<nodes.length;i++) {
          const a=nodes[i],b=clones[i];
            if(a.tagName==='INPUT' || a.tagName==='SELECT') b.setAttribute('value',a.value);
          for(const k of [...b.getAttributeNames()]) {
            if(!['id','class','role','for','value','type','aria-label','aria-checked','placeholder','name'].includes(k)) b.removeAttribute(k);
            if(k==='value' && a.tagName==='BUTTON') b.removeAttribute(k);
          }
        }
        copy.querySelectorAll('script,style,svg,img').forEach(e=>e.remove());
        return copy.outerHTML;
      };
      for(const root of ['#checkout-section-address','#checkout-section-shipping']) {
        const el=document.querySelector(root);
        if(el)nodes.push(clean(el));
      }
      const fields=['Subtotal','Shipping','Tax','Discount','Total'];
      for(const label of fields) {
        const els=[...document.querySelectorAll('span')].filter(e=>e.children.length===0 && e.innerText.trim()===label && e.getBoundingClientRect().width);
        if(els.length) nodes.push(clean(els.at(-1).parentElement));
      }
      return nodes.join('\\n');
    }""")


def visit(page,path,mode,previous):
    page.set_extra_http_headers({"x-local-study-fault":mode,"x-local-study-previous":previous} if mode else {})
    response=page.goto(ISOLATED+path,wait_until="domcontentloaded",timeout=75000)
    assert response and response.ok
    expect(methods(page).first).to_be_visible(timeout=30000)
    return summarize(page),raw_dom(page)


def healthy(data,fam):
    a,b,req=data["a"],data["b"],data["input"]
    selected=[r for r in b["rows"] if r["selected"]]
    rates=lambda stage:sorted((r["id"],r["price"]) for r in stage["rows"])
    unchanged=[k for k in OBSERVED_CONTACT if k not in req]
    if any(a[k]!=b[k] for k in unchanged) or any(b[k]!=v for k,v in req.items() if k!="rate"):
        return False
    if fam!="rate":
        return (b["subtotal"]==a["subtotal"] and rates(a)==rates(b) and all(b[k]>=0 for k in ("total","shipping","tax")))
    return (rates(a)==rates(b) and len(selected)==1 and selected[0]["id"]==req["rate"]
            and b["shipping"]==selected[0]["price"] and b["subtotal"]==a["subtotal"]
            and b["total"]==b["subtotal"]+b["shipping"]+b["tax"]+b["discount"])


def capture(page,job):
    family=job["family"]
    path,a,req,previous=prepare(page,job)
    def run(mode):
        b,dom=visit(page,path,mode,previous)
        return dict(a=a,b=b,input=req),dom
    clean,dom=run("")
    if not healthy(clean,family):
        clean,dom=run("")
    assert healthy(clean,family),("clean",req,{k:(v,clean["b"][k]) for k,v in a.items() if clean["b"][k]!=v})
    benign, faults, doms = {},{},{"clean":dom}
    for name in BENIGN[family]:
        other, raw=run(name)
        assert healthy(other,family),(name,other["b"])
        if (other,raw)!=(clean,dom):
            benign[name]=other
            doms[name]=raw
    for name in (DEV if job["split"]=="development" else TEST)[family]:
        other,raw=run(name)
        assert not healthy(other,family),(name,other["b"])
        faults[name]=other
        doms[name]=raw
    recovered,_=run("")
    assert recovered==clean
    return dict(job=job,clean=clean,benign=benign,faults=faults),doms


def worker(jobs):
    with sync_playwright() as engine:
        browser=launch(engine)
        for job in jobs:
            file=HERE/"observations"/f"{job['id']}.json"
            if file.exists():
                continue
            for _ in range(3):
                page=local_page(browser)
                try:
                    data,dom=capture(page,job)
                    save(HERE/"dom"/f"{job['id']}.json",dom)
                    save(file,data)
                    print(job["id"],len(data["benign"]),len(data["faults"]),flush=True)
                    break
                except Exception as e:
                    print(job["id"],type(e).__name__,(str(e).splitlines() or ["no details"])[0][:900],flush=True)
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
    elif mode=="capture":
        jobs=read(HERE/"plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker,(jobs[i::4] for i in range(4))))
    elif mode=="verify":
        before,after=read(HERE/"prior_sha256.json"),manifest()
        assert all(after.get(k)==v for k,v in before.items())
        print("Previous files verified",len(before))
