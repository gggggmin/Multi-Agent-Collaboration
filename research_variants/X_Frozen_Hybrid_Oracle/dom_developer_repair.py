"""Repair a DOM mapping using only a developer snapshot before replay scoring."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from dom_pilot import (HERE, PROMPT, FIELDS, Compact, compact, clean_map, extract, launch, obtain,
                       read,save,sync_playwright,common_m,analyze)


def main():
    original=obtain()
    record=read(HERE/"observations"/"rate_0.json")
    html=read(HERE/"dom"/"rate_0.json")["clean"]
    with sync_playwright() as engine:
        browser=launch(engine)
        page=browser.new_page()
        page.context.route("**/*",lambda route:route.abort())
        page.set_content(html,wait_until="domcontentloaded")
        output=extract(page,original["model"])
        expected=record["clean"]["b"]
        errors={key:dict(observed=output.get(key),expected=expected[key]) for key in (*FIELDS,"rows")
                if output.get(key)!=expected[key]}
        browser.close()
    repaired_path=HERE/"dom_developer_repaired_binding.json"
    if repaired_path.exists():
        repaired=read(repaired_path)
    else:
        rec=common_m.ask("dom_repair",PROMPT+"\n根据开发页面的提取错误修正绑定。仅返回完整映射 JSON。",
            dict(previous=original["model"],developer_errors=errors,developer_markup=compact(html)),cap=1400)
        repaired=dict(model=clean_map(rec["result"]),rule=original["rule"],developer_errors=errors,
                      id=rec["request_id"],tokens=rec["usage"]["total_tokens"])
        save(repaired_path,repaired)
    choices=read(HERE/"chosen_before_scoring.json")["3"]
    jobs=[j for j in read(HERE/"plan.json") if j["split"]=="holdout"]
    with ThreadPoolExecutor(4) as pool:
        results=dict(pool.map(lambda job:analyze(job,repaired,choices[job["id"]]["hybrid"]),jobs))
    final={}
    for method in ("rule","model"):
        counts,fields=Counter(),Counter()
        for item in results.values():
            row=item[method]
            counts.update(clean=row["evaluation"]["clean"],benign=len(row["evaluation"]["benign"]),
                          killed=len(row["evaluation"]["detected"]),doms=row["observations"])
            fields.update(row["correct"])
        final[method]=dict(metrics=counts,field_matches=fields)
    save(HERE/"dom_developer_repaired_results.json",dict(results=final,rows=results,
         mapping_calls=2,tokens=original["tokens"]+repaired["tokens"]))
    print(final,flush=True)


if __name__=="__main__":
    main()
