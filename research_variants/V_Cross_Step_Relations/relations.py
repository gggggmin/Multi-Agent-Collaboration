"""A bounded expression language for assertions over raw cart traces."""
import json

PHASES = ("before", "mid", "after", "reload")
OP = ("eq", "ne", "gt", "ge", "lt", "le")
GROUP = ("all", "other", "target")
AGG = ("rows", "ordered_rows", "keys", "qty_sum", "value_sum", "unit")


def expr_valid(expr, depth=0):
    if type(expr) is int:
        return abs(expr) <= 10_000_000
    if depth > 4 or not isinstance(expr, list) or not expr:
        return False
    if expr[0] in ("add", "sub", "mul"):
        return len(expr) == 3 and all(expr_valid(item, depth+1) for item in expr[1:])
    if expr[0] in ("subtotal", "total", "delta"):
        return len(expr) == 2 and expr[1] in PHASES
    if expr[0] in AGG:
        return len(expr) == 3 and expr[1] in PHASES and expr[2] in GROUP
    return False


def normalize(value):
    rules = value.get("checks", []) if isinstance(value, dict) else []
    out, used = [], set()
    for item in rules[:16] if isinstance(rules, list) else ():
        if not isinstance(item, dict):
            continue
        left, op, right = (item.get(field) for field in ("left", "op", "right"))
        if op not in OP or left == right or not expr_valid(left) or not expr_valid(right):
            continue
        pair = sorted([left, right], key=json.dumps) if op in ("eq", "ne") else [left, right]
        key = json.dumps([pair[0], op, pair[1]])
        if key not in used:
            out.append(dict(left=left, op=op, right=right))
            used.add(key)
    return out


def compute(expression, trace, job):
    if type(expression) is int:
        return expression
    op, a, *b = expression
    if op in ("add", "sub", "mul"):
        left, right = (compute(x, trace, job) for x in (a, b[0]))
        if type(left) is not int or type(right) is not int:
            return None
        return {"add": left+right, "sub": left-right, "mul": left*right}[op]
    if op == "delta":
        return 0 if a == "before" else job["actions"][0] if a == "mid" else sum(job["actions"])
    if op in ("subtotal", "total"):
        return trace[a][op]
    rows = trace[a]["rows"]
    if b[0] != "all":
        rows = [row for row in rows if (row["id"] == job["target"]) == (b[0] == "target")]
    if op in ("rows", "ordered_rows"):
        values = [(r["id"], r["qty"], r["unit"]) for r in rows]
        return sorted(values) if op == "rows" else values
    if op == "keys":
        return sorted(row["id"] for row in rows)
    if op == "qty_sum":
        return sum(row["qty"] for row in rows)
    if op == "value_sum":
        return sum(row["qty"] * row["unit"] for row in rows)
    if op == "unit":
        return rows[0]["unit"] if len(rows) == 1 else None
    raise ValueError(op)


def check(rule, trace, job):
    left, right = (compute(rule[x], trace, job) for x in ("left", "right"))
    if left is None or right is None or type(left) is not type(right):
        return False
    op = rule["op"]
    if op in ("eq", "ne"):
        return (left == right) == (op == "eq")
    if type(left) is not int:
        return False
    return {"gt": left>right, "ge": left>=right, "lt": left<right, "le": left<=right}[op]


def passes(rules, trace, job):
    return bool(rules) and all(check(rule, trace, job) for rule in rules)


def score(rules, job):
    clean = passes(rules, job["clean"], job)
    benign = [name for name, trace in job["benign"].items() if passes(rules, trace, job)]
    detected = [name for name, trace in job["faults"].items() if clean and not passes(rules, trace, job)]
    return dict(clean=clean, benign=benign, detected=detected)


def rule_pool():
    """Enumerate generic same-type temporal and accounting expressions."""
    rules = []
    def eq(left, right):
        rules.append(dict(left=left, op="eq", right=right))
    for stage in PHASES[1:]:
        for key in ("rows", "keys", "qty_sum", "value_sum"):
            eq([key, stage, "other"], [key, "before", "other"])
        eq(["qty_sum", stage, "target"], ["add", ["qty_sum", "before", "target"], ["delta", stage]])
        eq(["value_sum", stage, "target"], ["mul", ["qty_sum", stage, "target"], ["unit", "before", "target"]])
    for stage in PHASES:
        eq(["subtotal", stage], ["value_sum", stage, "all"])
        eq(["total", stage], ["subtotal", stage])
        eq(["total", stage], ["add", ["total", "before"], ["mul", ["delta", stage], ["unit", "before", "target"]]])
    # Stable across a reload regardless of whether the user edited the target.
    for key in ("rows", "keys", "qty_sum", "value_sum"):
        eq([key, "after", "all"], [key, "reload", "all"])
    eq(["subtotal", "after"], ["subtotal", "reload"])
    eq(["total", "after"], ["total", "reload"])
    return rules


def select(pool, budget, dev, ordered=False):
    allowed, coverages = [], []
    used = set()
    for rule in pool:
        key = json.dumps(rule, sort_keys=True)
        if key in used:
            continue
        if all(check(rule, row["clean"], row) and all(check(rule, trace, row) for trace in row["benign"].values())
               for row in dev):
            allowed.append(rule)
            coverages.append({(i,name) for i,row in enumerate(dev) for name,trace in row["faults"].items()
                              if not check(rule, trace, row)})
            used.add(key)
    limit = len(allowed) if budget == "all" else min(len(allowed), budget)
    if ordered:
        return allowed[:limit]
    chosen, covered = [], set()
    while len(chosen) < limit:
        best = max((i for i in range(len(allowed)) if i not in chosen),
                   key=lambda i: (len(coverages[i]-covered), -i))
        chosen.append(best)
        covered |= coverages[best]
    return [allowed[i] for i in chosen]
