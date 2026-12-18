"""Typed relational assertions and developer-only probe ranking."""
from copy import deepcopy
import json

OPS = ("eq", "ne", "lt", "le", "ge", "gt", "contains")
PHASES = ("a", "b", "input")
ROW_KEYS = ("id","name","price","qty","amount")
KEYS = ("subtotal","total","discount","paths","path")


def validate_tree(expr, depth=0):
    if depth > 5:
        return False
    if type(expr) in (int,bool):
        return abs(expr)<10_000_000
    if isinstance(expr,str):
        return expr in ROW_KEYS
    if not isinstance(expr,list) or not expr or not isinstance(expr[0],str):
        return False
    op=expr[0]
    if op in ("add","sub","mul"):
        return len(expr)==3 and all(validate_tree(item,depth+1) for item in expr[1:])
    if op in ("sum","len"):
        return len(expr)==2 and validate_tree(expr[1],depth+1)
    if op in ("asc","desc"):
        return len(expr)==2 and validate_tree(expr[1],depth+1)
    if op=="field":
        return len(expr)==3 and expr[1] in PHASES and expr[2] in KEYS
    if op in ("seq","map"):
        return len(expr)==3 and expr[1] in PHASES[:2] and validate_tree(expr[2],depth+1)
    return False


def key(rule):
    a,b=rule["left"],rule["right"]
    if rule["op"] in ("eq","ne"):
        a,b=sorted([a,b],key=json.dumps)
    return json.dumps([a,rule["op"],b],ensure_ascii=False)


def parse(obj):
    rows=obj.get("checks",[]) if isinstance(obj,dict) else []
    checks={}
    for check in rows[:18] if isinstance(rows,list) else ():
        if not isinstance(check,dict):
            continue
        rule={field:check.get(field) for field in ("left","op","right")}
        a,b=rule["left"],rule["right"]
        if rule["op"] in OPS and a!=b and validate_tree(a) and validate_tree(b):
            checks.setdefault(key(rule),rule)
    return list(checks.values())


def compute(expr, data, current=None):
    if type(expr) in (int,bool):
        return expr
    if isinstance(expr,str):
        return current[expr]
    op,*args=expr
    if op=="field":
        return data[args[0]][args[1]]
    if op in ("seq","map"):
        rows=data[args[0]]["rows"]
        if op=="seq":
            return [compute(args[1],data,r) for r in rows]
        return sorted((r["id"],compute(args[1],data,r)) for r in rows)
    values=[compute(arg,data,current) for arg in args]
    if op=="len":
        return len(values[0])
    if op=="sum":
        return sum(values[0])
    if op in ("asc","desc"):
        return values[0]==sorted(values[0],reverse=(op=="desc"))
    a,b=values
    if type(a) is not int or type(b) is not int:
        raise TypeError("Arithmetic operands must be integers")
    return {"add":a+b,"sub":a-b,"mul":a*b}[op]


def check(rule,data):
    try:
        a,b=(compute(rule[field],data) for field in ("left","right"))
        op=rule["op"]
        if op=="contains":
            return isinstance(a,list) and b in a
        if type(a) is not type(b):
            return False
        if op in ("eq","ne"):
            return (a==b)==(op=="eq")
        if type(a) is not int:
            return False
        return dict(lt=a<b,le=a<=b,gt=a>b,ge=a>=b)[op]
    except (TypeError,KeyError,ValueError):
        return False


def passes(rules, data):
    return bool(rules) and all(check(rule,data) for rule in rules)


def rule_pool(family):
    rules=[]
    def test(a,op,b):
        rules.append(dict(left=a,op=op,right=b))
    for col in ("id","name","price","qty","amount"):
        test(["map","a",col],"eq",["map","b",col])
    for phase in ("a","b"):
        test(["len",["seq",phase,"id"]],"gt",0)
        for qty in ("price","qty","amount"):
            test(["sum",["seq",phase,qty]],"gt",0)
    if family=="sort":
        test(["asc",["seq","a","price"]],"eq",True)
        test(["desc",["seq","b","price"]],"eq",True)
    if family=="detail":
        test(["field","b","paths"],"contains",["field","input","path"])
    if family=="handoff":
        for x in ("subtotal","total"):
            test(["field","a",x],"eq",["field","b",x])
        test(["sum",["seq","a",["mul","qty","price"]]],"eq",["field","a","subtotal"])
        test(["sum",["seq","a",["mul","qty","price"]]],"eq",["sum",["seq","b","amount"]])
        test(["sum",["seq","b","amount"]],"eq",["field","b","subtotal"])
        test(["add",["field","b","subtotal"],["field","b","discount"]],"eq",["field","b","total"])
    return rules


def valid_pool(pool,dev):
    accepted={}
    for rule in pool:
        if all(check(rule,row["clean"]) and all(check(rule,val) for val in row["benign"].values()) for row in dev):
            accepted.setdefault(key(rule),rule)
    return list(accepted.values())


def synth(dev):
    """Enumerate raw local perturbations using development data only."""
    for i, row in enumerate(dev):
        actual=row["clean"]
        known=[row["clean"],*row["benign"].values()]
        for phase in ("a","b"):
            for field,value in actual[phase].items():
                if type(value) is int:
                    modified=deepcopy(actual)
                    modified[phase][field]+=127
                    if modified not in known:
                        yield (i,f"{phase}.{field}",modified)
                elif field=="paths":
                    modified=deepcopy(actual)
                    modified[phase]["paths"]=[]
                    yield (i,f"{phase}.paths",modified)
            rows=actual[phase]["rows"]
            for j,r in enumerate(rows):
                for field,value in r.items():
                    modified=deepcopy(actual)
                    modified[phase]["rows"][j][field] = value + 1 if type(value) is int else value + "_different"
                    yield (i,f"{phase}.rows.{field}",modified)
            if len(rows)>1:
                reversed_rows=deepcopy(actual)
                reversed_rows[phase]["rows"].reverse()
                if reversed_rows not in known:
                    yield (i,f"{phase}.order",reversed_rows)
                for f in ("price","qty","amount"):
                    if f not in rows[0] or rows[0][f]==rows[-1][f]:
                        continue
                    exchanged=deepcopy(actual)
                    a,b=exchanged[phase]["rows"][0],exchanged[phase]["rows"][-1]
                    a[f],b[f]=b[f],a[f]
                    yield (i,f"{phase}.exchange.{f}",exchanged)


def select(pool,dev,budget,ordered=False,frontier=()):
    rules=valid_pool(pool,dev)
    n=len(rules) if budget=="all" else min(budget,len(rules))
    if ordered:
        return rules[:n]
    real=[t for row in dev for t in row["faults"].values()]
    probes=[trace for _,_,trace in synth(dev)]
    real_covers=[{i for i,t in enumerate(real) if not check(r,t)} for r in rules]
    probe_covers=[{i for i,t in enumerate(probes) if not check(r,t)} for r in rules]
    frontier_covers=[{i for i,t in enumerate(frontier) if not check(r,t)} for r in rules]
    chosen,caught,covered,novel=[],set(),set(),set()
    while len(chosen)<n:
        best=max((i for i in range(len(rules)) if i not in chosen),
                 key=lambda i:(len(real_covers[i]-caught),len(frontier_covers[i]-novel),
                               len(probe_covers[i]-covered),-i))
        chosen.append(best)
        caught|=real_covers[best]
        covered|=probe_covers[best]
        novel|=frontier_covers[best]
    return [rules[i] for i in chosen]
