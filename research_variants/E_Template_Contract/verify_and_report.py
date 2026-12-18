"""Verify saved rows and preservation, then generate the report from data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

from template_feedback_study import BUDGETS, SEEDS, STRENGTHS, difference, make_batch
from framework.rl.budgeted_healing import LOCAL_RULES, valid_repair

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"study_independent"

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify_previous():
    before = load(ROOT/"previous_versions.json")
    for relative,checksum in before.items():
        assert sha((ROOT.parent/relative).read_bytes())==checksum,relative
    return len(before)

def verify_template(data):
    groups = {(condition,seed):make_batch(seed,strength)
              for condition,strength in STRENGTHS.items() for seed in SEEDS}
    observed = {(r["condition"],r["seed"],r["budget"]) for r in data["rows"]}
    assert len(observed)==len(data["rows"])==len(groups)*len(BUDGETS)
    assert observed == {(*key,b) for key in groups for b in BUDGETS}
    for r in data["rows"]:
        tasks = groups[r["condition"],r["seed"]]
        assert r["dataset_hash"]==sha(json.dumps(tasks,sort_keys=True).encode())
        local = set()
        for task in tasks:
            arm = LOCAL_RULES.get(task["diagnosis"]["category"])
            if arm and valid_repair(task["outcomes"][arm]):
                local.add(task["id"])
        for method,ids in r["selected"].items():
            assert len(ids)==len(set(ids))==r["budget"] and not local.intersection(ids)
            effective = len(local)+sum(valid_repair(tasks[j]["outcomes"]["llm_rewrite"]) for j in ids)
            assert effective==r["counts"][method]
    for condition,by_budget in data["summary"].items():
        for budget,record in by_budget.items():
            subset = [r["counts"] for r in data["rows"]
                      if r["condition"]==condition and r["budget"]==int(budget)]
            assert len(subset)==80
            for name in record["means"]:
                assert abs(record["means"][name]-sum(r[name] for r in subset)/len(subset))<1e-10
            for name,value in record["comparisons"].items():
                assert value==difference([r["template"]-r[name] for r in subset])
    return len(observed)

def verify_browser(data):
    rows,cases = data["rows"],data["cases"]
    assert len({c["id"] for c in cases})==len(cases)==48
    assert len({(r["id"],r["candidate"]) for r in rows})==len(rows)==288
    summaries = data["summaries"]
    for case in cases:
        current = [r for r in rows if r["id"]==case["id"]]
        assert len(current)==6
        expected = [True]+[p["expected"] for p in case["heldout"]]
        for r in current:
            assert r["rule"]==case["rule"]
            assert r["heldout_valid"]==all(actual is label for actual,label in zip(r["heldout_preds"],expected,strict=True))
        samples = [p["sample"] for p in case["heldout"]]
        assert all(p["sample"] not in samples for probes in case["probes"].values() for p in probes)
    for name,metrics in summaries.items():
        filtered = [r for r in rows if name=="overall" or r["rule"]==name]
        for method,m in metrics.items():
            pairs = [(r["heldout_valid"],r["accepted"][method]) for r in filtered]
            assert m==dict(candidates=len(pairs),valid=sum(v for v,_ in pairs),accepted=sum(a for _,a in pairs),
                           false_accept=sum(a and not v for v,a in pairs),false_reject=sum(v and not a for v,a in pairs))
    return len(cases),len(rows)

def delta(rec):
    lo,hi=rec["ci95"]
    return f"{rec['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

def report(previous, template, browser):
    labels={"no_template_signal":"无关联","moderate":"中等关联","strong":"强关联"}
    lines=[
        "# 模板反馈共享与业务意图门禁独立样本实验","",
        f"本次在 E 版执行。逐文件 SHA-256 校验通过，已有副本及历史压缩包共 {previous} 个文件与本次开始前一致。A 至 D 版和 Final_Thesis_Suite 均可独立查看。","",
        "## 1　按页面模板共享反馈的收益","",
        "三种关联强度，各 80 批，每批 120 个故障。三种强度使用配对随机数，不能当作 240 组互相独立的证据。主对照在 24 次调用预算下进行。结果是含规则修复的平均严格有效修复数。方括号为按批次配对自助抽样的 95% 区间。","",
        "| 模板关联 | 预算 | 按模板共享 | 关闭模板 | 打乱标签 | 贪心 | 原预算迁移 | 共享相对关闭 | 共享相对打乱 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition,record in template["summary"].items():
        for budget,item in record.items():
            columns = [labels[condition],budget]
            columns += [f"{item['means'][k]:.2f}" for k in ("template","no_family","shuffled","greedy","budget_transfer")]
            columns += [delta(item["comparisons"][k]) for k in ("no_family","shuffled")]
            lines.append("|"+"|".join(columns)+"|")
    strong = template["summary"]["strong"]["24"]["comparisons"]
    lines += ["",f"预算 24 时，强关联与无关联之间的共享收益差为 **{delta(template['interaction_b24'])}** 个有效修复。强关联场景相对原预算迁移策略的差值为 **{delta(strong['budget_transfer'])}**。统计区间仅反映本次模拟批次。三个预算、三档强度之间共享批次，次要对照的区间未经多重比较调整。","",
              "两组共享消融均使用相同模型、类别信息、候选输入与反馈，关闭信息价值探索以隔离模板共享的作用。打乱标签保留各故障类别内部的模板频数并破坏对应关系。标签只影响同模板反馈聚合。合成结果由设定的成功率模型产生，真实页面是否具备相同结构需要另行验证。","",
              "## 2　把业务规则编译成反事实探针","",
              "使用明确的结构化规则与预期值。金额精确到分时，在目标值两侧各修改一分，并保留货币符号和千位分组等价的正样本。件数按一个单位校验并容许空白。购买状态验证禁用属性并容许文案变化。每个负探针须给出明确的否定，执行错误视为门禁失败。","",
              "在本地 Flask 的购物车、结算与商品目录页面上用 Chromium 执行。四个业务检查点各 12 个新夹具，每个场景 6 个手工构造的断言，总计 288 个断言实例。沿用上一版的金额探针，并为数量和库存补充固定探针作对照。独立评估用例采用不同数值变化或等价格式。库存布尔对照共用状态翻转逻辑，评估时额外改变按钮文案。","",
              "| 验收方法 | 通过数 | 误接收 | 误拒 |",
              "|---|---:|---:|---:|"]
    summary = browser["summaries"]
    for key,label in [("green_only","只看正常页"),("fixed_coarse","固定粗粒度探针"),
                      ("fixed_previous","上一版探针粒度"),("rule_generated","业务规则生成探针")]:
        row = summary["overall"][key]
        lines.append(f"|{label}|{row['accepted']}|{row['false_accept']}|{row['false_reject']}|")
    tolerance = [r for r in browser["rows"] if r["candidate"]=="tolerance_0.05"]
    old_t = sum(r["accepted"]["fixed_previous"] for r in tolerance)
    new_t = sum(r["accepted"]["rule_generated"] for r in tolerance)
    lines += ["",f"误接收指候选通过门禁，却在独立正负样本上给出错误判断。误拒指候选在独立样本上全部正确，却被门禁拒绝。允许 0.05 元误差的断言共 {len(tolerance)} 个，原探针放过 {old_t} 个，新门禁放过 {new_t} 个。","",
              "| 业务场景 | 断言数 | 独立样本上有效 | 上一版误接收 | 新版误接收 |",
              "|---|---:|---:|---:|---:|"]
    for key in ("cart_total","cart_quantity","checkout_total","catalog_stock"):
        row=summary[key]["rule_generated"]
        lines.append(f"|{key}|{row['candidates']}|{row['valid']}|{summary[key]['fixed_previous']['false_accept']}|{row['false_accept']}|")
    lines += ["","业务规则目前由人工整理为 JSON，探针生成和验收自动完成。结论限于所列规则、四类检查点和受控候选。48 个场景为评估单元，同场景的六个候选共享页面，不能按 288 个独立业务场景计算显著性。两部分实验没有调用外部模型。","",
              "## 3　复现","",
              "在副本内依次执行 python -B template_feedback_study.py、python -B independent_browser_study.py、python -B -m pytest -p no:cacheprovider -q tests tests_final_suite.py、python -B verify_and_report.py。业务规则在 business_requirements.json，独立评估样本在 heldout_cases.py，逐批与逐案例结果在 study_independent。"]
    (ROOT/"独立对照实验报告.md").write_text("\n".join(lines)+"\n",encoding="utf8")

def pack():
    archive=ROOT.parent/(ROOT.name+".zip")
    hashes={}
    with ZipFile(archive,"x",ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                continue
            assert not p.is_symlink() and (not p.name.startswith(".env") or p.name==".env.example")
            name=p.relative_to(ROOT.parent).as_posix()
            data=p.read_bytes()
            hashes[name]=sha(data)
            z.writestr(name,data)
    with ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(hashes)
        assert all(sha(z.read(name))==checksum for name,checksum in hashes.items())
    (ROOT.parent/(archive.name+".sha256")).write_text(sha(archive.read_bytes())+"\n",encoding="ascii")
    print(archive.name,len(hashes),"verified")

if __name__=="__main__":
    import sys
    previous=verify_previous()
    template=load(OUT/"template_feedback.json")
    browser=load(OUT/"business_guard.json")
    print("Verified",previous,"historical files,",verify_template(template),"batch/budget records,",verify_browser(browser),"browser scenarios/candidates")
    report(previous,template,browser)
    if "--pack" in sys.argv:
        pack()
