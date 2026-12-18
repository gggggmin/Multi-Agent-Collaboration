"""Prepare real fixtures, acquire real model patches, and evaluate them in Chromium."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright,Error
from spree_cases import BASE,scenarios
from spree_live_gate import check_patch,compile_probes,independent_samples,evaluate_probes
from live_llm import client,propose

OUT = Path(__file__).resolve().parent/"study_spree"
MEASURE_CLEAN = object()

def save(name,data):
    OUT.mkdir(exist_ok=True)
    dest = OUT/(name+".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(dest)

def load(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def launch(engine):
    path = Path.home()/"AppData/Local/ms-playwright"
    if path.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH",str(path))
    return engine.chromium.launch()

def navigate(page,route):
    response = page.goto(BASE+route,wait_until="domcontentloaded",timeout=45000)
    assert response and response.status==200 and urlparse(page.url).path==urlparse(BASE+route).path,route

def open_case(browser,case):
    ctx = browser.new_context()
    ctx.route("**/*",lambda route: route.continue_() if urlparse(route.request.url).hostname in
              {"127.0.0.1","localhost"} else route.abort())
    try:
        page = ctx.new_page()
        if case["setup"]:
            navigate(page,case["setup"])
            page.get_by_role("button",name="Add to Cart",exact=True).click(timeout=10000)
            page.get_by_role("dialog").get_by_role("link",name="Checkout").wait_for(timeout=15000)
        navigate(page,case["route"])
        ref = case["reference"]
        node = page.locator(ref["selector"])
        if "index" in ref:
            node = node.nth(ref["index"])
        node.wait_for(timeout=12000)
    except BaseException:
        ctx.close()
        raise
    return ctx,page

def inventory(page):
    # Public demo element descriptions only, with no form values, cookies or storage.
    return page.evaluate(r"""()=>[...document.querySelectorAll(
       'main :is(h1,h2,h3,input,button,a,label,span)')].filter(e=>e.getClientRects().length &&
        (e.tagName!=='SPAN'||e.children.length===0 && /^(US)?[$][0-9,.]+$/.test(e.textContent.trim())))
      .slice(0,25).map(e=>({tag:e.localName,id:e.id||undefined,type:e.getAttribute('type')||undefined,
       cls: typeof e.className==='string' ? e.className.split(' ').slice(0,4).join(' ') : undefined,
       href:/^\/us\/en\/products(?:\/[a-z0-9-]+)?$/.test(e.getAttribute('href')||'') ? e.getAttribute('href') : undefined,
       text:(e.innerText||'').trim().slice(0,96)}))""")

def prepare(repair_excluded=False):
    if (OUT/"fixtures.json").exists() and not repair_excluded:
        raise RuntimeError("Fixtures already recorded.")
    old = load("fixtures") if repair_excluded else {}
    if repair_excluded:
        assert not (OUT/"model_patches.jsonl").exists()
        save("fixture_precheck",old)
    jobs,excluded = old.get("jobs",[]),[]
    finished = {x["id"] for x in jobs}
    with sync_playwright() as engine:
        browser = launch(engine)
        for case in scenarios():
            if case["id"] in finished:
                continue
            ctx=None
            try:
                ctx,page = open_case(browser,case)
                assert check_patch(page,case["reference"]) is True,"healthy check did not pass"
                failed = check_patch(page,case["broken"])
                assert failed is False,"injected assertion did not fail"
                case["failure"] = "No matching element" if page.locator(case["broken"]["selector"]).count()==0 else "Actual value differs from stale assertion"
                case["public_elements"] = inventory(page)
                case["source"] = json.dumps(case["broken"],sort_keys=True)
                jobs.append(case)
                print("verified",case["id"],flush=True)
            except (AssertionError,Error) as error:
                excluded.append(dict(id=case["id"],reason=str(error).splitlines()[0][:240]))
                print("excluded",excluded[-1],flush=True)
            finally:
                if ctx is not None:ctx.close()
        browser.close()
    save("fixtures",dict(jobs=jobs,excluded=excluded))
    counts = {family:sum(c["family"]==family for c in jobs) for family in ("catalog","product","account","cart")}
    print("fixtures",counts,flush=True)
    if len(jobs)<20 or min(counts.values())<3:
        raise RuntimeError("Insufficient cross-template healthy controls")

def collect(model_override):
    plan = load("fixtures")
    jobs = plan["jobs"]
    assert 20<=len(jobs)<=28
    api,configured = client()
    model = model_override or configured
    if not model.startswith("deepseek-"):
        raise ValueError("Unexpected provider model")
    file = OUT/"model_patches.jsonl"
    past = {}
    if file.exists():
        for line in file.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            past[row["id"]]=row
    for j in jobs:
        if j["id"] in past and (past[j["id"]]["fixture_hash"]!=digest(j) or past[j["id"]]["requested_model"]!=model):
            raise RuntimeError("Existing candidate belongs to a different fixture or model.")
    pending = [j for j in jobs if j["id"] not in past]
    print("DeepSeek",model,"queued",len(pending),flush=True)
    with file.open("a",encoding="utf8") as log,ThreadPoolExecutor(max_workers=3) as pool:
        requests={pool.submit(propose,api,model,job):job for job in pending}
        for future in as_completed(requests):
            job=requests[future]
            rec=dict(id=job["id"],fixture_hash=digest(job),requested_model=model)
            try:
                rec.update(future.result())
            except Exception as error:
                rec["api_error"]=type(error).__name__
                rec["http_status"]=getattr(error,"status_code",None)
            log.write(json.dumps(rec,ensure_ascii=False)+"\n")
            log.flush()
            print(rec["id"],"real response" if rec.get("request_id") else rec,flush=True)

def frozen_page(ctx,page):
    # Freeze the rendered DOM so React cannot replace a mutated field during a probe.
    html = page.evaluate("""()=>{
      const clone = document.documentElement.cloneNode(true);
      clone.querySelectorAll('script,iframe,link[as=script],meta[http-equiv=refresh]').forEach(e=>e.remove());
      return '<!doctype html>'+clone.outerHTML;
    }""")
    snapshot=ctx.new_page()
    url=page.url
    snapshot.route(lambda requested: requested==url,
                   lambda route:route.fulfill(status=200,content_type="text/html; charset=utf-8",body=html))
    assert snapshot.goto(url,wait_until="load",timeout=15000).ok
    return snapshot

def assess(page,case,patch,*,clean=MEASURE_CLEAN):
    if clean is MEASURE_CLEAN:
        clean = check_patch(page,patch)
    ref = case["reference"]
    first = compile_probes(ref["read"],ref["expected"])
    second = independent_samples(ref["read"],ref["expected"])
    gate = evaluate_probes(page,ref,patch,first) if clean is True else []
    heldout = evaluate_probes(page,ref,patch,second) if clean is True else []
    return dict(target_passed=clean is True,clean_observed=clean,gate_passed=bool(gate) and all(x["passed"] for x in gate),
                independent_valid=bool(heldout) and all(x["passed"] for x in heldout),
                gate=gate,heldout=heldout)

def evaluate():
    jobs = load("fixtures")["jobs"]
    records = [json.loads(line) for line in (OUT/"model_patches.jsonl").read_text(encoding="utf8").splitlines()]
    by_id = {r["id"]:r for r in records}
    assert len(records)==len(by_id)==len(jobs)
    assert all(j["id"] in by_id and by_id[j["id"]]["fixture_hash"]==digest(j) for j in jobs)
    rows = []
    if (OUT/"browser_partial.json").is_file():
        save("browser_first_attempt",load("browser_partial"))
    with sync_playwright() as engine:
        browser = launch(engine)
        version = browser.version
        for case in jobs:
            reply = by_id[case["id"]]
            ctx,page = open_case(browser,case)
            try:
                ref = case["reference"]
                healthy = check_patch(page,ref)
                broken = check_patch(page,case["broken"])
                actual_clean = check_patch(page,reply.get("patch"))
                assert healthy is True and broken is False,case["id"]
                snapshot = frozen_page(ctx,page)
                assert check_patch(snapshot,ref) is True,case["id"]
                gold = assess(snapshot,case,ref)
                assert gold["gate_passed"] and gold["independent_valid"],(case["id"],gold)
                reset = dict(case["reference"], **{"assert":"skip"})
                if reset["read"]=="money":
                    reset.update({"assert":"tolerance","tolerance":"0.05"})
                control = assess(snapshot,case,reset)
                assert control["target_passed"] and not control["independent_valid"],case["id"]
                actual = assess(snapshot,case,reply.get("patch"),clean=actual_clean)
                rows.append(dict(id=case["id"],family=case["family"],diagnosis=case["diagnosis"],
                                 source=case["source"],note=reply.get("api_error"),model=reply.get("model"),
                                 usage=reply.get("usage",{}),target=actual,control_weak=control,gold=gold))
                save("browser_partial",dict(chromium=version,rows=rows))
                print(case["id"],actual["target_passed"],actual["gate_passed"],actual["independent_valid"],flush=True)
            finally:
                ctx.close()
        browser.close()
    save("browser",dict(chromium=version,rows=rows))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","collect","evaluate"))
    parser.add_argument("--model")
    parser.add_argument("--repair-excluded",action="store_true")
    args=parser.parse_args()
    if args.phase=="collect":
        collect(args.model)
    elif args.phase=="prepare":
        prepare(args.repair_excluded)
    else:
        evaluate()
