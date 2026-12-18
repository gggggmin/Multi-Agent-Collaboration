"""Generate and compare temporal assertions under a fixed budget."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys

from collect_cart import FAMILIES, HERE, read, save
from relations import check, normalize, rule_pool, score, select
import common_m

common_m.HERE = HERE
BUDGETS = (1,2,3,5,"all")
GRAMMAR = """阶段 before（操作前）、mid（第一步后）、after（操作全部完成）、reload（刷新后）。
每阶段原始字段 rows 为商品 id/qty/unit 数组（金额为整数美分），另有 subtotal、total。
断言 JSON {"checks":[{"left":["表达式", "..."],"op":"eq","right":["表达式","..."]}]}。
表达式可用整数，也可用数组：
["rows",阶段,范围] 按商品身份排序后的行元组 (id,qty,unit)。
["ordered_rows",阶段,范围] 按界面顺序的同样元组。
["keys",阶段,范围] 按身份排序的商品列表。
["qty_sum",阶段,范围] 数量之和；["value_sum",阶段,范围] 单价乘数量后求和。
["unit",阶段,"target"] 单一目标商品单价，缺失返回不可比较。
["subtotal",阶段] 与 ["total",阶段] 读取页面字段。
["delta",阶段] 是由任务操作参数得到的目标商品数量累计变化，非页面读数。
范围 "all"、"target"、"other" 分别为全部、操作对象、非操作对象。
["add",表达式,表达式]、["sub",...,...]、["mul",...,...] 可组合计算。
比较 op 为 eq/ne/ge/gt/le/lt。不要输出 Python 或 JS。
保持正确的行排序变化、金额等价格式。商品名、价格与起始数量会随输入变化。"""
INITIAL = "归纳业务要求在多个阶段之间的关系。请按测试价值给出 4 到 9 个候选，每个候选只比较两个表达式。优先保证断言能在不同商品、单价与初始件数下复用。只返回 JSON。"
REVISION = "复核首轮候选，提出能覆盖独立业务错误的补充关系。只返回没有完全重复的候选，必须符合业务要求与表达式语法，只返回 JSON。"
FEEDBACK = REVISION + " 利用开发反例提供的成对真实业务观察。优先补充首轮全候选仍无法发现的问题；具体测试商品与观察值只用于理解行为，不要写死。"
TASKS = {
    "increase": "点击一次增加目标数量，刷新后应保留变更。商品单价和其他商品明细不受影响，金额按购物车计算。无额外费用。",
    "remove": "移除目标商品的整行，刷新后保持移除。其他商品明细不应改变，金额反映剩余商品。无额外费用。",
    "undo": "目标商品加一，确认中间状态，再减一。最终应恢复初始业务状态，刷新后保持。其他商品与单价不应改变，金额应反映每一步。无额外费用。",
}


def lookup(job):
    return read(HERE/"trajectories"/f"{job['id']}.json")


def ask(stage, prompt, payload):
    rec = common_m.ask(stage, prompt+"\n"+GRAMMAR, payload, 1700)
    return normalize(rec["result"]), dict(id=rec["request_id"], tokens=rec["usage"]["total_tokens"])


def development_pairs(dev, initial):
    results = []
    for row in dev:
        for fault, trace in row["faults"].items():
            changed_phases = [p for p in trace if trace[p] != row["clean"][p]]
            used = [i for i, rule in enumerate(initial) if not check(rule, trace, row)]
            results.append(dict(fault=fault, target=row["target"], actions=row["actions"],
                                first_pool_detecting_indices=used,
                                normal={p:row["clean"][p] for p in changed_phases},
                                faulty={p:trace[p] for p in changed_phases}))
    return results


def candidate(job, dev):
    file = HERE/"candidates"/f"{job['id']}.json"
    if file.exists():
        return read(file)
    family = job["family"]
    payload = dict(task=TASKS[family], operation=family, target_product=job["products"][0][1],
                   development=[dict(target=row["target"], actions=row["actions"], clean=row["clean"],
                                     benign_reload=[v["reload"] for v in row["benign"].values()]) for row in dev])
    initial, first = ask("initial", INITIAL, payload)
    generic, generic_call = ask("generic", REVISION, payload | dict(previous=initial))
    feedback, feedback_call = ask("feedback", FEEDBACK, payload | dict(previous=initial,
                                      development_pairs=development_pairs(dev, initial)))
    data = dict(job=job, initial=initial, generic=initial+generic, feedback=initial+feedback,
                costs=dict(initial=first,generic=generic_call,feedback=feedback_call))
    save(file,data)
    print(job["id"], len(initial), len(generic), len(feedback), flush=True)
    return data


def run(jobs):
    dev = {f:[lookup(j) for j in jobs if j["family"] == f and j["split"] == "development"] for f in FAMILIES}
    holdout = [job for job in jobs if job["split"] == "holdout"]
    assert all(len(rows)==2 for rows in dev.values()) and len(holdout)==18
    with ThreadPoolExecutor(6) as pool:
        responses = list(pool.map(lambda j: candidate(j,dev[j["family"]]), holdout))
    selectors = {}
    for b in BUDGETS:
        output = {}
        for job, items in zip(holdout,responses,strict=True):
            train = dev[job["family"]]
            output[job["id"]] = dict(rule=select(rule_pool(),b,train), single=select(items["initial"],b,train,True),
                                     initial_greedy=select(items["initial"],b,train),
                                     generic=select(items["generic"],b,train), feedback=select(items["feedback"],b,train))
        selectors[str(b)] = output
    save(HERE/"selections.json",selectors)
    scored = {}
    for b in BUDGETS:
        scored[str(b)] = {}
        for job, items in zip(holdout,responses,strict=True):
            actual = lookup(job)
            initial = select(items["initial"], "all", dev[job["family"]])
            initial_detected = set(score(initial,actual)["detected"])
            scored[str(b)][job["id"]] = {}
            for name, checks in selectors[str(b)][job["id"]].items():
                outcome = score(checks,actual)
                outcome.update(total_benign=len(actual["benign"]), total_faults=len(actual["faults"]),
                               new_detected=[x for x in outcome["detected"] if x not in initial_detected],
                               count=len(checks))
                scored[str(b)][job["id"]][name] = outcome
    cost = {}
    for name, stages in (("single",("initial",)),("generic",("initial","generic")),("feedback",("initial","feedback"))):
        calls = [r["costs"][x] for r in responses for x in stages]
        cost[name] = dict(calls=len(calls), tokens=sum(c["tokens"] for c in calls))
    archive = [read(p) for p in (HERE/"calls").glob("*/*.json")]
    report = {}
    for b, rows in scored.items():
        summary = {}
        for method in next(iter(rows.values())):
            count, mechanisms, compare = Counter(), Counter(), Counter()
            for row in rows.values():
                result = row[method]
                count.update(dict(clean=int(result["clean"]), killed=len(result["detected"]),
                                  benign=len(result["benign"]), faults=result["total_faults"],
                                  benign_total=result["total_benign"], new_detected=len(result["new_detected"]),
                                  effective_kills=len(result["detected"]) if len(result["benign"]) == result["total_benign"] else 0))
                mechanisms.update(result["detected"])
                a, q = len(result["detected"]), len(row["generic"]["detected"])
                compare["win" if a>q else "loss" if a<q else "tie"] += 1
            summary[method] = dict(count) | dict(by_mechanism=mechanisms, vs_generic=compare)
        report[b] = summary
        print(b,{method:[s["clean"],s["benign"],s["killed"]] for method,s in summary.items()}, flush=True)
    save(HERE/"summary.json",dict(results=report,cost=cost,
         unique_responses=len({r["request_id"] for r in archive}),
         actual_tokens=sum(r["usage"]["total_tokens"] for r in archive)))
    save(HERE/"results.json",scored)


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="seal":
        files=("protocol.md","relations.py","collect_cart.py","store_copy.py","experiment.py")
        save(HERE/"protocol_sha256.json",{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    else:
        for f,digest in read(HERE/"protocol_sha256.json").items():
            assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==digest
        run(read(HERE/"plan.json"))
