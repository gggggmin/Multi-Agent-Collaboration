"""Same real candidate outcomes, equal request budgets, toggle only template sharing."""
from __future__ import annotations
import json
import os
from collections import Counter
from pathlib import Path
import random
from zipfile import ZIP_DEFLATED,ZipFile

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var,"1")

import numpy as np
import torch
from innovation2_intent_voi import dispatch_intent_voi
from run_spree_live import OUT,digest,load,save
from verify_and_report import verify_previous,sha

ROOT = Path(__file__).resolve().parent
BUDGETS = (6,12,20)

def project(rows):
    pairs = {}
    for row in rows:
        # Runtime gate result is the only feedback. Held-out evaluation is inaccessible to the ranker.
        target = row["target"]
        outcome=dict(target_passed=target["target_passed"],contract_preserved=target["gate_passed"],
                     regression_passed=target["gate_passed"])
        pairs[row["id"]] = outcome
    return pairs

def simulate(rows):
    torch.set_num_threads(1)
    outcomes = project(rows)
    summaries,records={},[]
    for budget in BUDGETS:
        for seed in range(50):
            ordered=rows.copy()
            random.Random(seed).shuffle(ordered)
            observable=[{k:r[k] for k in ("id","diagnosis","source","family")} for r in ordered]
            pair={}
            for name,enable in (("shared",True),("disabled",False)):
                replay=dispatch_intent_voi(observable,budget,seed,lambda row,_:outcomes[row["id"]],
                                           variant="no_voi",local=False,enable_family=enable)
                assert replay["calls"]==replay["spent"]==budget
                selected=[ordered[index] for index,_,_ in replay["trace"]]
                assert len({r["id"] for r in selected})==budget
                pair[name]=dict(
                    valid=sum(r["target"]["gate_passed"] and r["target"]["independent_valid"] for r in selected),
                    spurious=sum(r["target"]["gate_passed"] and not r["target"]["independent_valid"] for r in selected),
                    tokens=sum(r["usage"].get("total_tokens") or 0 for r in selected),ids=[r["id"] for r in selected])
            assert pair["shared"]["ids"][0]==pair["disabled"]["ids"][0]
            records.append(dict(budget=budget,seed=seed,order=[r["id"] for r in ordered],**pair))
        subset=[r for r in records if r["budget"]==budget]
        diff=np.asarray([r["shared"]["valid"]-r["disabled"]["valid"] for r in subset])
        summaries[budget]=dict(
            means={arm:{k:float(np.mean([r[arm][k] for r in subset])) for k in ("valid","tokens","spurious")}
                   for arm in ("shared","disabled")},
            difference=float(diff.mean()),orders=dict(wins=int(sum(diff>0)),ties=int(sum(diff==0)),losses=int(sum(diff<0))))
    save("paired_replay",dict(summary=summaries,records=records))
    return summaries

def metrics(rows):
    weak=[r for r in rows if r["target"]["target_passed"] and not r["target"]["independent_valid"]]
    valid=[r for r in rows if r["target"]["target_passed"] and r["target"]["independent_valid"]]
    return dict(n=len(rows),green=sum(r["target"]["target_passed"] for r in rows),valid=len(valid),
                gate=sum(r["target"]["gate_passed"] for r in rows),weak=len(weak),
                blocked=sum(not r["target"]["gate_passed"] for r in weak),
                valid_blocked=sum(not r["target"]["gate_passed"] for r in valid))

def verify_collection(rows):
    fixtures={x["id"]:x for x in load("fixtures")["jobs"]}
    record_list=[json.loads(line) for line in
                 (OUT/"model_patches.jsonl").read_text(encoding="utf8").splitlines()]
    replies={r["id"]:r for r in record_list}
    assert len(fixtures)==len(rows)==len(replies)==len(record_list)
    request_ids={r.get("request_id") for r in record_list}
    assert None not in request_ids and len(request_ids)==len(fixtures)
    assert {r["id"] for r in rows}==set(fixtures)==set(replies)
    for r in rows:
        job=fixtures[r["id"]]
        reply=replies[r["id"]]
        assert digest(job)==reply["fixture_hash"]
        assert r["usage"]==reply["usage"] and r["family"]==job["family"]
        for result in (r["target"],r["control_weak"],r["gold"]):
            for key in ("gate","heldout"):
                assert all(o["passed"]==(o["expected"] is o["observed"]) for o in result[key])
            assert result["gate_passed"]==(bool(result["gate"]) and all(o["passed"] for o in result["gate"]))
            assert result["independent_valid"]==(bool(result["heldout"]) and all(o["passed"] for o in result["heldout"]))
        assert r["gold"]["gate_passed"] and r["gold"]["independent_valid"]
        assert r["control_weak"]["target_passed"] and not r["control_weak"]["independent_valid"]

def report(browsers,summary,prior):
    rows=browsers["rows"]
    models=Counter(r["model"] for r in rows if r["model"])
    assert sum(models.values())==len(rows)
    fixture=load("fixtures")
    tokens=sum(r["usage"].get("total_tokens") or 0 for r in rows)
    lines=["# Spree 新故障真实模型补丁实验","",
           f"本地 Spree 实例与 Chromium {browsers['chromium']} 实际运行。收集 {len(rows)} 个新测试故障的真实模型补丁，模型为 {', '.join(models)}，共 {tokens:,} tokens。采集时先确认健康测试通过，再确认修改过的测试失败。故障植入测试断言和定位，不改变商城实现。","",
           f"此前版本及压缩包共 {prior:,} 个文件通过运行前后 SHA-256 对照。","",
           "## 1　真实补丁和门禁","",
           "| 页面模板 | 故障数 | 正常页通过 | 独立样本有效 | 伪修复 | 门禁拦下伪修复 | 门禁误拒有效补丁 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for group in ("catalog","product","account","cart","total"):
        m=metrics([r for r in rows if group=="total" or r["family"]==group])
        lines.append("|"+group+"|"+"|".join(str(m[k]) for k in ("n","green","valid","weak","blocked","valid_blocked"))+"|")
    blocked=sum(not r["control_weak"]["gate_passed"] for r in rows)
    counts=metrics(rows)
    if counts["weak"]==0:
        lines += ["","本批模型补丁未出现伪修复，因而没有真实模型伪修复可用于估计拦截率。下面的阳性对照检验门禁对已知弱断言的反应。"]
    lines += ["",f"正常页通过且独立样本失败的补丁计为伪修复。另配置 {len(rows)} 个已知伪修复作为阳性对照，门禁拦下 {blocked} 个。阳性对照按业务规则选取跳过断言或放宽金额误差的候选，单列于真实模型结果。","",
              "基于人工编写的业务规则生成正负探针。模型只能提出选择器、读取方式和断言。跳过检查、弱金额容差等候选允许进入评估。正常页面检查在运行中的 Spree 上执行。反事实探针在实时渲染的 DOM 副本中执行，以避免 React 在探针期间刷新页面。第一轮购物车定位排除与浏览器复测中断均保留了中间记录。独立评估与门禁分别使用预定的数值、格式或语义扰动。布尔状态共享可翻转状态空间。","",
              "## 2　模板共享配对回放","",
              "| 调用预算 | 开启时平均有效修复 | 关闭时平均有效修复 | 开启减关闭 | 胜 / 平 / 负 | 开启 / 关闭平均 tokens |",
              "|---:|---:|---:|---:|---|---|"]
    for b,r in summary.items():
        a,c=r["means"]["shared"],r["means"]["disabled"]
        wins,ties,losses=(r["orders"][k] for k in ("wins","ties","losses"))
        lines.append(f"|{b}|{a['valid']:.2f}|{c['valid']:.2f}|{r['difference']:+.2f}|{wins} / {ties} / {losses}|{a['tokens']:.1f} / {c['tokens']:.1f}|")
    if all(r["target"]["gate_passed"] and r["target"]["independent_valid"] for r in rows):
        lines += ["","本批候选全部有效，两组在各预算下都达到了有效修复数上限，无法区分模板共享的修复收益。"]
    lines += ["","相同初始顺序、相同真实模型补丁、相同调用次数。唯一变化是同页面模板反馈是否共享。两组观察门禁反馈，独立评估仅用于计算最终严格有效修复数。50 种访问顺序重复使用同一批故障，用于检验对顺序的敏感性。","",
              "本次采集与浏览器评估均实际执行，调度策略比较采用同批候选离线回放。覆盖四类页面模板，每个模板样本有限。未开展真实网站部署或在线 A/B。校验文件保存预检查通过与排除的条目、补丁返回 ID、token 消耗与逐步骤决策。","",
              "## 3　复现","",
              "已有结果可用 python -B spree_replay.py 重算。重新采集时先启动本地 Spree，再运行 prepare、collect 和 evaluate。collect 使用项目根目录 .env.local 或环境变量中的凭据，已采集的同一补丁会被复用。既有样本不需要重复付费请求。"]
    if fixture["excluded"]:
        lines+=["","健康检查阶段排除条目 "+", ".join(c["id"]+"（"+c["reason"]+"）" for c in fixture["excluded"])+"。"]
    (ROOT/"Spree实验报告.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("guards",metrics(rows),"controls rejected",blocked,"tokens",tokens,flush=True)
    print(summary,flush=True)

def pack():
    path=ROOT.parent/(ROOT.name+".zip")
    count=0
    with ZipFile(path,"x",ZIP_DEFLATED,compresslevel=6) as archive:
        for file in sorted(ROOT.rglob("*")):
            if not file.is_file() or file.suffix==".log" or "__pycache__" in file.parts:
                continue
            assert not file.is_symlink() and (not file.name.startswith(".env") or file.name==".env.example")
            archive.write(file,file.relative_to(ROOT.parent).as_posix())
            count+=1
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==count
    path.with_name(path.name+".sha256").write_text(sha(path.read_bytes())+"\n",encoding="ascii")
    print("Verified archive",count,flush=True)

if __name__=="__main__":
    import sys
    browser=load("browser")
    verify_collection(browser["rows"])
    previous=verify_previous()
    report(browser,simulate(browser["rows"]),previous)
    if "--pack" in sys.argv:
        pack()
