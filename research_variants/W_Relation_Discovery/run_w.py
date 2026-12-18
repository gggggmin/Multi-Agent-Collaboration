"""Compare raw-data relation synthesis with probe-selected template and LLM baselines."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys

from collect_w import FAMILIES, HERE, healthy, read, save
from expressions_w import check, key, parse, passes, rule_pool, select, synth, valid_pool
import common_m

common_m.HERE=HERE
BUDGETS=(1,2,3,5,"all")
TASK={
    "sort":"对同一个分类目录先按价格升序再降序。比较同一分类、相同商品与价格映射，以及排序方向。允许同价不同顺序、展示格式变化、两次浏览均生效的合法商品调价。",
    "detail":"用户从分类商品卡进入详情。保持商品身份、名称、价格和来自的分类线索。允许等价格式和前后一致的合法调价。",
    "handoff":"购物车数量修改后进入结算预览，商品身份、件数和各商品金额应准确传递。购物车行有单价，结算行有行金额。没有税费和运费，结算可显示一项有效优惠。允许行重排和等价显示格式。",
}
GRAMMAR="""输入 a、b 为流程两个阶段，input.path 是测试的分类路由（若适用）。rows 为原始项，每条可有 id、name、price（单价）、qty、amount（行金额）。subtotal,total,discount 为整数美分，discount 为负数或0；paths 为可见导航路径。
输出 JSON {"checks":[{"left":表达式,"op":"eq","right":表达式}]}。
表达式允许整数、布尔值、作用于 map 或 seq 的行字段 "id","name","price","qty","amount"。
["field","a或b或input","subtotal或total或discount或paths或path"] 读标量或路径列表。
["seq","a或b",表达式] 保留原行顺序的列，例如 ["seq","b","price"]。
["map","a或b",表达式] 将表达式作用于每行，返回按商品身份排序的 (id,value) 多重集，例如 ["map","a",["mul","qty","price"]]。
["asc",表达式] 和 ["desc",表达式] 判断列表是否单调，允许相等。
["sum",表达式]，["len",表达式]，["mul",表达式,表达式]，["add",表达式,表达式]，["sub",表达式,表达式]。
比较 op 支持 eq,ne,lt,le,gt,ge,contains（左边为列表）。不允许执行脚本。只写在任意合法样本上成立的要求，禁止固定商品名、价格、顺序等非必要细节。"""
INITIAL="根据任务和开发正常、良性轨迹归纳跨阶段断言，按重要性返回至少4条至多10条候选。只返回 JSON。"
REVIEW="复核已有候选，补充当前缺少的有效关系，特别留意关系成立的业务条件。只返回额外候选 JSON。"
GUIDE=REVIEW+" 给出的开发探针是完整零模型模板与首轮候选都放过的变动。先判断变化是否真违反契约，再提出能隔离问题且不误报良性变化的关系。你可以写前后跨字段、逐商品匹配的表达式。"


def load(job):
    return read(HERE/"observations"/f"{job['id']}.json")


def ask(role,prompt,payload):
    response=common_m.ask(role,prompt+"\n"+GRAMMAR,payload,1400)
    return parse(response["result"]),dict(id=response["request_id"],tokens=response["usage"]["total_tokens"])


def gap(dev,baseline):
    cases=[(i,"actual:"+name,trace) for i,record in enumerate(dev) for name,trace in record["faults"].items()]
    cases.extend(synth(dev))
    uncaught=[(i,f,t) for i,f,t in cases if not baseline or passes(baseline,t)]
    return uncaught


def gap_examples(dev,holes):
    result={}
    for i,tag,trace in holes:
        if tag not in result:
            before=dev[i]["clean"]
            changed={phase:trace[phase] for phase in ("a","b") if trace[phase]!=before[phase]}
            result[tag]=dict(case=tag,development_example=i,changed=changed)
    return list(result.values())[:8]


def collect(job,dev):
    path=HERE/"candidate_pools"/f"{job['id']}.json"
    if path.exists():
        assert read(path)["job"]==job
        return read(path)
    family=job["family"]
    payload=dict(task=TASK[family],workflow=family,scenario=job["category"] if family!="handoff"
                 else [p[1] for p in job["products"]],
                 development=[dict(normal=d["clean"],benign=list(d["benign"].values())) for d in dev])
    initial,c1=ask("initial",INITIAL,payload)
    baseline=valid_pool(rule_pool(family)+initial,dev)
    uncovered=gap(dev,baseline)
    generic,c2=ask("generic",REVIEW,payload | dict(previous=initial))
    guided,c3=ask("guided",GUIDE,payload | dict(previous=initial,uncovered=gap_examples(dev,uncovered)))
    accepted=valid_pool(initial,dev)
    already={key(r) for r in baseline}
    novel=[r for r in valid_pool(guided,dev) if key(r) not in already and any(not check(r,t) for _,_,t in uncovered)]
    record=dict(job=job,initial=accepted,generic=accepted+generic,guided=accepted+novel,
                raw_guided=guided,admitted=novel,gaps=len(uncovered),cost=dict(initial=c1,generic=c2,guided=c3))
    save(path,record)
    print(job["id"],"gap",len(uncovered),"guided proposed/admitted",len(guided),len(novel),flush=True)
    return record


def evaluate(rules,row):
    clean=passes(rules,row["clean"])
    return dict(clean=int(clean),benign=[n for n,c in row["benign"].items() if passes(rules,c)],
                detected=[n for n,c in row["faults"].items() if clean and not passes(rules,c)])


def run(jobs):
    dev={f:[load(j) for j in jobs if j["family"]==f and j["split"]=="development"] for f in FAMILIES}
    holdout=[j for j in jobs if j["split"]=="holdout"]
    assert len(holdout)==18 and all(len(rows)==2 for rows in dev.values())
    with ThreadPoolExecutor(6) as executor:
        pools=list(executor.map(lambda j:collect(j,dev[j["family"]]),holdout))
    choices={}
    for budget in BUDGETS:
        choices[str(budget)]={}
        for job,pool in zip(holdout,pools,strict=True):
            train=dev[job["family"]]
            base=rule_pool(job["family"])
            full_rule=valid_pool(base,train)
            full_initial=pool["initial"]
            holes=[t for _,_,t in gap(train,valid_pool(full_rule+full_initial,train))]
            choices[str(budget)][job["id"]]=dict(
                rule=select(base,train,budget),
                initial=select(full_initial,train,budget,ordered=True),
                initial_probe=select(full_initial,train,budget),
                generic=select(pool["generic"],train,budget),
                guided_same_rank=select(pool["guided"],train,budget),
                guided=select(pool["guided"],train,budget,frontier=holes),
                all_rule=full_rule,all_initial=full_initial)
    save(HERE/"frozen_choices.json",choices)
    observed={j["id"]:load(j) for j in holdout}
    for row in observed.values():
        family=row["job"]["family"]
        assert healthy(row["clean"],family)
        assert all(healthy(t,family) for t in row["benign"].values())
        assert all(not healthy(t,family) for t in row["faults"].values())
    summaries,paired={},{}
    for budget,scenarios in choices.items():
        score,rows={},{}
        for task,methods in scenarios.items():
            row=observed[task]
            all_rule=set(evaluate(methods["all_rule"],row)["detected"])
            all_initial=set(evaluate(methods["all_initial"],row)["detected"])
            rows[task]={}
            for method,assertions in methods.items():
                result=evaluate(assertions,row)
                exclusive=set(result["detected"])-all_rule-all_initial
                rows[task][method]=result | dict(novel=sorted(exclusive), count=len(assertions))
                group=score.setdefault(method,dict(overall=Counter(),faults=Counter(),families={}))
                summary=dict(clean=result["clean"],benign=len(result["benign"]),benign_total=len(row["benign"]),
                             killed=len(result["detected"]),total=len(row["faults"]),novel=len(exclusive))
                group["overall"].update(summary)
                group["faults"].update(result["detected"])
                group["families"].setdefault(row["job"]["family"],Counter()).update(summary)
            novel=set(rows[task]["guided"]["novel"])
            rows[task]["guided"]["novel_vs_generic"]=sorted(novel-set(rows[task]["generic"]["detected"]))
        summaries[budget]=score
        paired[budget]=rows
        print(budget,{k:dict(v["overall"]) for k,v in score.items()},flush=True)
    archive=[read(f) for f in (HERE/"calls").glob("*/*.json")]
    stages=dict(initial=("initial",),generic=("initial","generic"),guided=("initial","guided"))
    cost={method:dict(calls=len(st)*len(pools),tokens=sum(p["cost"][s]["tokens"] for p in pools for s in st))
          for method,st in stages.items()}
    save(HERE/"summary.json",dict(by_budget=summaries,cost=cost,
        actual_calls=len({r["request_id"] for r in archive}),actual_tokens=sum(r["usage"]["total_tokens"] for r in archive),
        admission=dict(tasks_with_gap=sum(p["gaps"]>0 for p in pools),admitted=sum(len(p["admitted"]) for p in pools))))
    save(HERE/"results.json",paired)


if __name__=="__main__":
    frozen=HERE/"experiment_sha256.json"
    filenames=("collect_w.py","store.py","expressions_w.py","run_w.py","plan.json","protocol.md")
    code={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in filenames}
    if len(sys.argv)>1 and sys.argv[1]=="seal":
        assert not frozen.exists()
        save(frozen,code)
    else:
        assert read(frozen)==code
        run(read(HERE/"plan.json"))
