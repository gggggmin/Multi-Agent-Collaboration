"""Frozen comparison of rule and one-/two-call oracle candidate pools."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from itertools import chain
import random
import sys

from collect_x import FAMILIES, HERE, OBSERVED_CONTACT, healthy, read, save
import common_m
sys.path.insert(0, str(HERE.parent/"W_Relation_Discovery"))
import expressions_w as dsl

common_m.HERE=HERE
BUDGETS=(1,2,3,5,"all")
CONTACT=OBSERVED_CONTACT
MONEY=("subtotal","shipping","discount","tax","total")
ATTRS=(*CONTACT,*MONEY,"rate","selected_rate","selected_cost","selected_count")
dsl.KEYS=tuple(dict.fromkeys(dsl.KEYS+ATTRS))
TASK={
    "contact":"修改游客结算的联系邮箱后重新打开预览。新邮箱应保存，已有收货资料与可用运费选项保持一致。没有支付。电子邮件域大小写、电话标点和金额显示格式可能发生等价变化。",
    "address":"仅修改游客结算地址的邮编后重新打开。显示提交的新邮编，保留姓名、联系电话、街道、公寓等未修改字段。可选运费应继续存在。营业测试允许电话标点、域大小写或运费选项顺序变化。",
    "rate":"选择指定运费后重新打开结算预览。正确选项应保持，所选报价等于订单运费，订单合计等于小计加运费、税与带符号优惠。可用费率和联系资料保持一致。显示格式和顺序可能变化。",
}
GRAMMAR="""断言操作数取自 a（操作前）、b（重新打开的页面）、input（用户这次输入）。
contact/address 可以读取页面前后的 email,first,last,city,street,apt,zip,phone,country。
input 仅有本次修改项 email 或 zip，或者所选 rate。b 有 selected_rate, selected_cost, selected_count；
a、b 都有运费选项 rows，其中 id 为名称，price 为报价。subtotal,shipping,tax,discount,total 金额均为整数美分，优惠是有符号值。
输入值已清理电话分隔符、邮箱域大小写与货币格式。
表达式：["field","a或b或input","字段名"]；整数、布尔常量；
["seq","a或b","id或price"]；["map","a或b","id或price"] 得到按名称排序的 (id,value) 数组；
["add",表达式,表达式]、["sub",表达式,表达式]、["sum",表达式]、["len",表达式]。
仅输出 JSON {"checks":[{"left":表达式,"op":"eq","right":表达式}]}。op 为 eq,ne,ge,gt,le,lt,contains。
输出通用关系，避免固定具体邮箱、地址、金额或页面顺序。"""
FIRST="你是自动化测试设计师，根据任务和开发实例提出最多12条按重要性排列的业务断言。"
SECOND="复核首轮候选，补充业务目标没有覆盖的有效断言。只列新增候选。"


def enrich(trace):
    result=deepcopy(trace)
    for phase in ("a","b"):
        status=result[phase]
        selected=[r for r in status["rows"] if r["selected"]]
        status.update(selected_rate=selected[0]["id"] if selected else "",
                      selected_cost=selected[0]["price"] if selected else -1,selected_count=len(selected))
    return result


def load(job):
    raw=read(HERE/"observations"/f"{job['id']}.json")
    return raw | dict(clean=enrich(raw["clean"]),benign={k:enrich(v) for k,v in raw["benign"].items()},
                      faults={k:enrich(v) for k,v in raw["faults"].items()})


def rule_pool(family):
    result=[]
    def eq(left,right):
        result.append(dict(left=left,op="eq",right=right))
    def f(phase,key):
        return ["field",phase,key]
    modified={"contact":"email","address":"zip","rate":None}[family]
    if modified:
        eq(f("b",modified),f("input",modified))
    else:
        eq(f("b","selected_rate"),f("input","rate"))
        eq(f("b","selected_count"),1)
        eq(f("b","shipping"),f("b","selected_cost"))
        eq(f("b","total"),["add",["add",f("b","subtotal"),f("b","shipping")],
                           ["add",f("b","tax"),f("b","discount")]])
    for field in CONTACT:
        if field!=modified:
            eq(f("b",field),f("a",field))
    eq(["map","a","price"],["map","b","price"])
    eq(f("b","subtotal"),f("a","subtotal"))
    return result


def probes(dev):
    # The reused raw-row probe generator supports numeric and text columns.
    # Radio selection is already exposed through selected_rate/cost/count scalars.
    compatible=deepcopy(dev)
    for example in compatible:
        for trace in (example["clean"],*example["benign"].values(),*example["faults"].values()):
            for phase in ("a","b"):
                for row in trace[phase]["rows"]:
                    row.pop("selected",None)
    yield from dsl.synth(compatible)
    for i,row in enumerate(dev):
        clean=row["clean"]
        for field in CONTACT+("selected_rate",):
            altered=deepcopy(clean)
            altered["b"][field]=clean["b"][field]+"_sample"
            if altered not in row["benign"].values():
                yield (i,"b."+field,altered)


def choose(candidates,dev,budget,ordered=False):
    valid=dsl.valid_pool(candidates,dev)
    cap=len(valid) if budget=="all" else min(len(valid),budget)
    if ordered:
        return valid[:cap]
    real=[state for job in dev for state in job["faults"].values()]
    synthetic=[s for _,_,s in probes(dev)]
    real_bits=[{i for i,t in enumerate(real) if not dsl.check(r,t)} for r in valid]
    virtual_bits=[{i for i,t in enumerate(synthetic) if not dsl.check(r,t)} for r in valid]
    chosen,actual,virtual=[],set(),set()
    while len(chosen)<cap:
        idx=max((i for i in range(len(valid)) if i not in chosen),
                key=lambda i:(len(real_bits[i]-actual),len(virtual_bits[i]-virtual),-i))
        chosen.append(idx)
        actual|=real_bits[idx]
        virtual|=virtual_bits[idx]
    return [valid[i] for i in chosen]


def ask(role,system,payload,limit=1500):
    record=common_m.ask(role,system+"\n"+GRAMMAR,payload,limit)
    return dsl.parse(record["result"]),dict(id=record["request_id"],tokens=record["usage"]["total_tokens"])


def generate(job, dev):
    path=HERE/"candidates"/f"{job['id']}.json"
    if path.exists():
        row=read(path)
        assert row["job"]==job
        return row
    task=job["family"]
    payload=dict(task=TASK[task],scenario=job["i"],development=[
        dict(normal=row["clean"],benign=[t["b"] for t in row["benign"].values()]) for row in dev])
    first,c1=ask("initial",FIRST,payload)
    revised,c2=ask("generic",SECOND,payload | dict(previous=first))
    result=dict(job=job,initial=first,generic=first+revised,cost={"initial":c1,"generic":c2})
    save(path,result)
    print(job["id"],len(first),len(revised),flush=True)
    return result


def evaluate(pred,row):
    clean=dsl.passes(pred,row["clean"])
    return dict(clean=int(clean),benign=[k for k,v in row["benign"].items() if dsl.passes(pred,v)],
                detected=[k for k,v in row["faults"].items() if clean and not dsl.passes(pred,v)])


def inputs():
    plan=read(HERE/"plan.json")
    by={fam:[load(j) for j in plan if j["family"]==fam and j["split"]=="development"] for fam in FAMILIES}
    assert all(len(rows)==2 for rows in by.values())
    held=[j for j in plan if j["split"]=="holdout"]
    assert len(held)==18
    return by,held


def select_all(held,dev,pools):
    selected={}
    for budget in BUDGETS:
        out={}
        for job,pool in zip(held,pools,strict=True):
            family=job["family"]
            train=dev[family]
            initial=pool["initial"]
            rules=rule_pool(family)
            out[job["id"]]=dict(rule=choose(rules,train,budget),single=choose(initial,train,budget,True),
                single_probe=choose(initial,train,budget),generic=choose(pool["generic"],train,budget),
                hybrid=choose(rules+initial,train,budget))
        selected[str(budget)]=out
    return selected


def score(choices,holdouts):
    truth={job["id"]:load(job) for job in holdouts}
    for row in truth.values():
        mode=row["job"]["family"]
        assert healthy(row["clean"],mode)
        assert len(row["faults"])==4 and all(not healthy(t,mode) for t in row["faults"].values())
        assert all(healthy(t,mode) for t in row["benign"].values())
    results,totals={},{}
    for budget,scenario in choices.items():
        rows,total={},{}
        for task,methods in scenario.items():
            obs=truth[task]
            rows[task]={}
            for method,checks in methods.items():
                ev=evaluate(checks,obs)
                rows[task][method]=ev | dict(rules=len(checks),faults=len(obs["faults"]),benign_total=len(obs["benign"]))
                metrics=Counter(clean=ev["clean"], benign=len(ev["benign"]), benign_total=len(obs["benign"]),
                            killed=len(ev["detected"]),faults=len(obs["faults"]),
                            effective_kills=len(ev["detected"]) if len(ev["benign"])==len(obs["benign"]) else 0)
                group=total.setdefault(method,dict(overall=Counter(),families=defaultdict(Counter),mechanisms=Counter()))
                group["overall"].update(metrics)
                group["families"][obs["job"]["family"]].update(metrics)
                group["mechanisms"].update(ev["detected"])
        results[budget]=rows
        totals[budget]=total
        print(budget,{method:dict(data["overall"]) for method,data in total.items()},flush=True)
    return results,totals


def comparisons(results):
    stats={}
    rng=random.Random(1245)
    for budget,cases in results.items():
        stats[budget]={}
        for baseline in ("rule","single","single_probe","generic"):
            diffs=[len(arms["hybrid"]["detected"])-len(arms[baseline]["detected"]) for arms in cases.values()]
            draw=sorted(25*sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(4000))
            stats[budget][baseline]=dict(delta_pp=25*sum(diffs)/len(diffs),
                  win_tie_loss=[sum(d>0 for d in diffs),sum(d==0 for d in diffs),sum(d<0 for d in diffs)],
                  bootstrap_interval=[draw[100],draw[3899]])
    return stats


def run():
    dev,held=inputs()
    with ThreadPoolExecutor(6) as pool:
        records=list(pool.map(lambda j:generate(j,dev[j["family"]]),held))
    choices=select_all(held,dev,records)
    save(HERE/"chosen_before_scoring.json",choices)
    results,summary=score(choices,held)
    save(HERE/"outcomes.json",results)
    cost={}
    for method,stages in (("single",("initial",)),("generic",("initial","generic")),("hybrid",("initial",))):
        calls=list(chain.from_iterable([r["cost"][key] for key in stages] for r in records))
        cost[method]=dict(calls=len(calls),tokens=sum(c["tokens"] for c in calls))
    save(HERE/"summary.json",dict(by_budget=summary,cost=cost,paired=comparisons(results)))


if __name__=="__main__":
    file=HERE/"sealed.json"
    filepaths=["experiment_x.py","collect_x.py","store_x.py","protocol.md","plan.json"]
    code={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in filepaths}
    code["W expressions"]=hashlib.sha256((HERE.parent/"W_Relation_Discovery"/"expressions_w.py").read_bytes()).hexdigest()
    if len(sys.argv)>1 and sys.argv[1]=="seal":
        assert not file.exists()
        save(file,code)
    else:
        assert code==read(file)
        run()
