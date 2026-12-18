"""Evaluate one language-model-generated DOM binding against fixed selectors."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
from html.parser import HTMLParser
import re
import sys

from collect_x import HERE, LABELS, email, launch, parse_money, read, save, sync_playwright
from experiment_x import CONTACT,MONEY,enrich,evaluate
import common_m

common_m.HERE=HERE
FIELDS=(*CONTACT,*MONEY)
IDENTIFIERS=dict(first="first_name",last="last_name",street="address1",apt="address2",
                 city="city",zip="postal_code",phone="phone",country="country",state="state")
FIXED={
    "selectors":{
        "email":'#checkout-section-address input[type="email"]',
        **{key:f'#checkout-section-address [id$="-{v}"]' for key,v in IDENTIFIERS.items()},
        **{key:f'div:has(> span:text-is("{key.capitalize()}")) > span:last-child' for key in MONEY if key!="total"},
        "total":'div:has(> span:text-is("Total")) > div > span:last-child',
    },
    "rates":dict(rows='#checkout-section-shipping label:has([role="radio"])',
                 name=":scope > div > span:last-child", price=":scope > span:last-child",
                 radio='[role="radio"]'),
}


class Compact(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out=[]
        self.choices=0

    def handle_starttag(self, tag, attrs):
        if tag=="option":
            self.choices+=1
        if self.choices:
            return
        keys=("id","role","aria-label","placeholder","type","value","aria-checked")
        text="".join(f' {k}="{escape(v or "")}"' for k,v in attrs if k in keys)
        self.out.append(f"<{tag}{text}>")

    def handle_endtag(self,tag):
        if tag=="option":
            self.choices=max(0,self.choices-1)
        elif not self.choices:
            self.out.append(f"</{tag}>")

    def handle_data(self,data):
        if not self.choices and data.strip():
            self.out.append(escape(data.strip()))


def compact(html):
    parser=Compact()
    parser.feed(html)
    return "".join(parser.out)


PROMPT="""为送货结算页生成可复用的 DOM 提取绑定。只输出 JSON {"selectors":{"字段":"选择器"},"rates":{"rows":"选择器","name":"相对选择器","price":"相对选择器","radio":"相对选择器"}}。
使用 Playwright CSS 选择器，可用 :has、:text-is。每个非空字段定位唯一节点，金额字段定位金额文本，联系人和地址字段定位输入框。rates.rows 选择每条运费报价的独立容器，另外三项在单条容器内定位名称、金额和 role=radio 控件。只给选择器，不生成脚本。页面片段已保留结构，省略下拉选项。不要写死数值或商品、客户数据。Tax、Discount 可能不出现，仍应基于同类汇总项定义定位方式。"""


def clean_map(data):
    data=data if isinstance(data,dict) else {}
    selectors=data.get("selectors")
    rates=data.get("rates")
    def safe(mapping,key):
        value=mapping.get(key) if isinstance(mapping,dict) else None
        # Always pass as a CSS selector. Bound the expression and use read-only locator operations.
        return value if isinstance(value,str) and 0<len(value)<300 and not any(
            x in value for x in (">>","javascript:", "xpath=", "\n")) else None
    return dict(selectors={key:safe(selectors,key) for key in FIELDS},
                rates={key:safe(rates,key) for key in ("rows","name","price","radio")})


def obtain():
    path=HERE/"dom_binding.json"
    if path.exists():
        return read(path)
    ids=("contact_0","rate_0")
    result=common_m.ask("dom_mapping",PROMPT,dict(fields=FIELDS,
        developer_markup=[compact(read(HERE/"dom"/f"{key}.json")["clean"]) for key in ids]),cap=1300)
    output=dict(model=clean_map(result["result"]),rule=FIXED,development=list(ids),
                id=result["request_id"],tokens=result["usage"]["total_tokens"])
    save(path,output)
    return output


def node(root, selector):
    if not selector:
        return None
    matches=root.locator("css="+selector)
    return matches.first if matches.count()==1 else None


def extract(page,mapping):
    values={}
    for field in FIELDS:
        try:
            loc=node(page,mapping["selectors"].get(field))
            if loc is None:
                values[field]=0 if field in ("tax","discount") else None
            elif field in MONEY:
                values[field]=parse_money(loc.text_content(timeout=700))
            else:
                raw=loc.get_attribute("value",timeout=700)
                raw=raw.strip() if isinstance(raw,str) else None
                if raw is not None:
                    if field=="email":
                        raw=email(raw)
                    if field=="phone":
                        raw=re.sub(r"\D","",raw)
                    if field=="state" and raw.casefold() in ("ny","new york"):
                        raw="NY"
                values[field]=raw
        except Exception:
            values[field]=None
    rates=mapping["rates"]
    values["rows"]=None
    if not all(rates.values()):
        return values
    try:
        rows=page.locator("css="+rates["rows"])
        if not 1<=rows.count()<=15:
            return values
        result=[]
        for row in rows.all():
            name,price,radio=[node(row,rates[key]) for key in ("name","price","radio")]
            if name is None or price is None or radio is None:
                return values
            picked=radio.get_attribute("aria-checked",timeout=700)
            if picked not in ("false","true"):
                return values
            result.append(dict(id=name.text_content(timeout=700).strip(),price=parse_money(price.text_content(timeout=700)),
                               selected=picked=="true"))
        values["rows"]=result
    except Exception:
        pass
    return values


def score_field(values,expected):
    correct=Counter()
    for field in FIELDS:
        correct[field]+=values[field]==expected[field]
    correct["rows"]+=values["rows"] is not None and sorted(values["rows"],key=lambda r:r["id"])==sorted(expected["rows"],key=lambda r:r["id"])
    return correct


def analyze(job, maps, checks):
    key=job["id"]
    saved=read(HERE/"observations"/f"{key}.json")
    dom=read(HERE/"dom"/f"{key}.json")
    cases={"clean":saved["clean"]} | saved["benign"] | saved["faults"]
    report={}
    with sync_playwright() as engine:
        browser=launch(engine)
        page=browser.new_page()
        page.context.route("**/*",lambda route:route.abort())
        for method in ("rule","model"):
            extracted={}
            correct=Counter()
            for name,original in cases.items():
                page.set_content(dom[name],wait_until="domcontentloaded")
                state=extract(page,maps[method])
                correct.update(score_field(state,original["b"]))
                # A fully absent rate mapping is counted as a mapping failure and yields an empty list.
                if state["rows"] is None:
                    state["rows"]=[]
                extracted[name]=enrich(original | {"b":state})
            example=dict(clean=extracted["clean"],benign={k:extracted[k] for k in saved["benign"]},
                         faults={k:extracted[k] for k in saved["faults"]})
            report[method]=dict(correct=correct,observations=len(cases),evaluation=evaluate(checks,example))
        browser.close()
    return key,report


def main():
    maps=obtain()
    choices=read(HERE/"chosen_before_scoring.json")["3"]
    jobs=[j for j in read(HERE/"plan.json") if j["split"]=="holdout"]
    with ThreadPoolExecutor(4) as pool:
        rows=dict(pool.map(lambda job:analyze(job,maps,choices[job["id"]]["hybrid"]),jobs))
    results={}
    for method in ("rule","model"):
        metrics,correct=Counter(),Counter()
        for value in rows.values():
            row=value[method]
            ev=row["evaluation"]
            metrics.update(clean=ev["clean"],benign=len(ev["benign"]),killed=len(ev["detected"]),doms=row["observations"])
            correct.update(row["correct"])
        results[method]=dict(metrics=metrics,field_matches=correct)
    save(HERE/"dom_results.json",dict(results=results,rows=rows,model_tokens=maps["tokens"],model_calls=1))
    print(results,flush=True)


if __name__=="__main__":
    main()
