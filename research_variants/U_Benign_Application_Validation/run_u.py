"""Train on development trajectories and compare assertions at fixed budgets."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from math import log1p
from pathlib import Path
import sys

from collect_u import CONTRACT, HERE, check_clause, prior
import common_m
from sklearn.feature_extraction.text import TfidfVectorizer

common_m.HERE = HERE
sys.path.insert(0, str(HERE.parent / "T_Contract_Counterfactual_Synthesis"))
from probes import generate_generic_probes

BUDGETS = (3, 4, 5, 6, "all")
TASK = {
    "catalog": ("最低价筛选应显示有效条件和非空商品列表。每个商品显示价格，均不低于下限，不出现重复商品链接。"
                "列表总数不得小于当前页商品数。可因目录调整而出现数量和价格变化。"),
    "search": ("搜索词存在。标题显示搜索词，至少有一条相关结果，无重复商品。价格可见，第一项链接打开相符详情且价格一致。"
               "结果规模和无语义影响的格式可变。"),
    "checkout": ("结算摘要需保留两个输入商品及件数，各行金额等于对应商品价格乘件数，小计及合计等于输入商品金额之和，币种保持美元。"
                 "结算行顺序和等价金额格式可变。本任务无运费、优惠或税。"),
}
FIELD_DESC = dict(filter_visible="最低价标记是否显示", visible_count="实际可见商品条数",
                  minimum_price="商品卡最小显示价格（美分），无商品时为0", reported_count="页面显示的商品总数",
                  missing_prices="可见商品中缺失价格的条数", duplicate_links="重复商品链接数",
                  heading_mentions_query="搜索标题是否包含输入词", irrelevant_titles="不匹配关键词的标题数",
                  first_link_ok="首个结果链接所达详情与商品标题是否一致", first_listed_price="首个商品列表标价（美分）",
                  item_count="结算可见输入商品数", item_quantity="结算中输入商品的件数合计",
                  line_amount_error="各目标商品行金额与输入价格的绝对偏差之和（美分）",
                  subtotal_cents="显示小计（美分）", total_cents="显示合计（美分）", currency="显示货币代码")
REF_DESC = dict(floor_cents="最低价输入（美分）", visible_count="当前可见商品条数",
                detail_price="实际打开的商品详情价格（美分），无有效详情时为-1",
                expected_items="结算前加入的不同商品数", expected_quantity="结算前加入的总件数",
                expected_total="使用输入商品及件数计算的总金额（美分）",
                sum_of_rendered_lines="结算页面所有已识别商品行金额之和（美分）", expected_currency="USD")
REFS = {
    "catalog": ("floor_cents", "visible_count"),
    "search": ("visible_count", "detail_price"),
    "checkout": ("expected_items", "expected_quantity", "expected_total", "sum_of_rendered_lines", "expected_currency"),
}
INITIAL = """依据业务契约编写可执行的业务断言，允许最多 10 个候选，按重要性排序。使用输入字段与参考量。
写跨字段关系时使用 ref，常量使用 value。禁止凭空固定有效页面可能变化的目录条数或商品价格。
仅返回 JSON {"checks":[{"field":"字段名","op":"eq","ref":"参考量名"},{"field":"字段名","op":"ge","value":1}]}。
op 仅支持 eq、ne、lt、le、gt、ge。金额为美分。"""
GENERIC = """复核首批断言，从契约发现遗漏和可变字段上的过强或过弱断言。只返回新候选，格式 JSON {"checks":[]}。使用同一字段和参照量。"""
CF = GENERIC + """输入还包含从独立开发正常轨迹生成、仍未被首批断言拒绝的反事实探针。
结合合同和可接受的开发变化判断其业务意义，补充应捕获的跨字段错误。保持符合契约的业务变化可以通过。"""


def ask(stage, prompt, payload):
    rec = common_m.ask(stage, prompt, payload, 750)
    return rec["result"], dict(id=rec["request_id"], tokens=rec["usage"]["total_tokens"])


def normalize(response, family):
    rules = response.get("checks") if isinstance(response, dict) else None
    allowed = {field for field, _, _ in CONTRACT[family]}
    results = []
    for item in rules[:12] if isinstance(rules, list) else ():
        if not isinstance(item, dict):
            continue
        field, op, ref = item.get("field"), item.get("op"), item.get("ref")
        if not isinstance(field, str) or field not in allowed or op not in ("eq", "ne", "gt", "ge", "lt", "le"):
            continue
        if isinstance(ref, str) and ref in REFS[family]:
            rule = (field, op, "@" + ref)
        elif type(item.get("value")) in (int, bool, str) and not str(item["value"]).startswith("@"):
            rule = (field, op, item["value"])
        else:
            continue
        if rule not in results:
            results.append(rule)
    return results


def accept(checks, obs):
    return bool(checks) and all(check_clause(c, obs) for c in checks)


def positives(rows):
    return [observation for row in rows for observation in (row["control"], *row["benign"].values())]


def fit(pool, development, budget, weights, lam, method="cover"):
    good = positives(development)
    valid = [c for c in pool if all(check_clause(c, row) for row in good)]
    limit = len(valid) if budget == "all" else min(budget, len(valid))
    if method == "order":
        return valid[:limit]
    probes = synth(development)
    coverage = [{i for i, (_, obs) in enumerate(probes) if not check_clause(c, obs)} for c in valid]
    chosen, killed, counts = [], set(), Counter()
    while len(chosen) < limit:
        def rank(i):
            field = valid[i][0]
            gain = sum(weights[probes[p][0]] for p in coverage[i] - killed)
            return (gain + lam * weights[field] * (log1p(counts[field]+1) - log1p(counts[field])), -i)
        i = max((i for i in range(len(valid)) if i not in chosen), key=rank)
        chosen.append(i)
        counts[valid[i][0]] += 1
        killed |= coverage[i]
    return [valid[i] for i in chosen]


def synth(development):
    acceptable = positives(development)
    result = []
    for row in development:
        baseline = row["control"]
        for _, field, mutated in generate_generic_probes(baseline["obs"]):
            candidate = dict(obs=mutated, refs=baseline["refs"])
            if not any(item["obs"] == candidate["obs"] and item["refs"] == candidate["refs"] for item in acceptable):
                result.append((field, candidate))
    return result


def infer(family, development):
    controls = [row["control"] for row in development]
    checks = []
    for field, _, _ in CONTRACT[family]:
        matching = [key for key in REFS[family] if key != field and all(
            type(c["obs"][field]) is type(c["refs"][key]) and c["obs"][field] == c["refs"][key] for c in controls)]
        if matching:
            checks.append((field, "eq", "@" + matching[0]))
        elif all(c["obs"][field] == controls[0]["obs"][field] for c in controls):
            checks.append((field, "eq", controls[0]["obs"][field]))
    return checks


def payload_for(job):
    family = job["family"]
    info = (dict(floor=job["floor"]) if family == "catalog" else dict(keyword=job["term"])
            if family == "search" else dict(products=[p[1] for p in job["products"]]))
    return dict(contract=TASK[family], fixture=info,
                fields={f: FIELD_DESC[f] for f, _, _ in CONTRACT[family]},
                references={name: REF_DESC[name] for name in REFS[family]})


def gen(job, development):
    file = HERE / "candidates" / f"{job['id']}.json"
    if file.exists():
        return prior.read(file)
    family = job["family"]
    payload = payload_for(job)
    result, base_call = ask("initial", INITIAL, payload)
    initial = normalize(result, family)
    survivors = Counter(field for field, obs in synth(development) if accept(initial, obs))
    extra = dict(previous=initial)
    generic, generic_call = ask("generic", GENERIC, payload | extra)
    revised, revise_call = ask("feedback", CF, payload | extra | dict(surviving_fields=survivors,
        allowed_development_changes=[case["obs"] for row in development for case in row["benign"].values()]))
    def merge(result):
        return initial + [rule for rule in normalize(result, family) if rule not in initial]
    record = dict(initial=initial, generic=merge(generic), feedback=merge(revised),
                  calls=dict(initial=base_call, generic=generic_call, feedback=revise_call), job=job)
    prior.save(file, record)
    return record


def weights_for(family, beta):
    fields = [f for f, _, _ in CONTRACT[family]]
    features = TfidfVectorizer(analyzer="char", ngram_range=(1,3), sublinear_tf=True).fit_transform(
        [TASK[family]] + [FIELD_DESC[f] for f in fields])
    sims = (features[1:] @ features[0].T).toarray().ravel()
    return {field: 1 + beta * float(val) for field, val in zip(fields, sims, strict=True)}


def evaluate(checks, data):
    clean = accept(checks, data["control"])
    return dict(clean=int(clean), benign_pass=sum(accept(checks, row) for row in data["benign"].values()),
                benign_total=len(data["benign"]), killed=sum(
                    clean and not accept(checks, fault) for fault in data["faults"].values()),
                total=len(data["faults"]), detected=[tag for tag, fault in data["faults"].items()
                                                    if clean and not accept(checks, fault)])


def lookup(job):
    return prior.read(HERE / "observations" / f"{job['id']}.json")


def calibration(jobs):
    dev = {family: [lookup(job) for job in jobs if job["split"] == "development" and job["family"] == family]
           for family in CONTRACT}
    assert all(len(rows) == 2 for rows in dev.values())
    cases = [(row, [other], gen(row["job"], [other]))
             for rows in dev.values() for row, other in (rows, list(reversed(rows)))]
    ranking = []
    for beta in (0, 1, 2):
        for lam in (0, 1, 4):
            aggregated = Counter()
            for row, train, pools in cases:
                weights = weights_for(row["job"]["family"], beta)
                chosen = fit(pools["feedback"], train, 4, weights, lam)
                aggregated.update({k: v for k,v in evaluate(chosen, row).items() if type(v) is int})
            key = (aggregated["clean"], aggregated["benign_pass"], aggregated["killed"], -beta, -lam)
            ranking.append(dict(key=key, beta=beta, lam=lam, dev=dict(aggregated)))
    best = max(ranking, key=lambda row: row["key"])
    state = dict(beta=best["beta"], lam=best["lam"], tau=0, calibration=ranking,
                 protocol_sha256=hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    prior.save(HERE / "frozen_parameters.json", state)
    print("Dev-only calibration", best, flush=True)
    return dev


def score_holdout(jobs):
    parameters = prior.read(HERE / "frozen_parameters.json")
    assert parameters["script_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dev = {family: [lookup(job) for job in jobs if job["family"] == family and job["split"] == "development"]
           for family in CONTRACT}
    holdouts = [job for job in jobs if job["split"] == "holdout"]
    # No holdout observations are used for prompts or choosing the assertions.
    with ThreadPoolExecutor(6) as pool:
        candidates = list(pool.map(lambda job: gen(job, dev[job["family"]]), holdouts))
    sums = {}
    per_method = {}
    for budget in BUDGETS:
        results = {}
        for job, pool in zip(holdouts, candidates, strict=True):
            family = job["family"]
            development = dev[family]
            weights = weights_for(family, parameters["beta"])
            lam = parameters["lam"]
            def choose(p, method="cover"):
                return fit(p, development, budget, weights, lam, method)
            # Freeze each method's selection before reading its held-out observations.
            selected = dict(snapshot=choose(infer(family, development)),
                            single=choose(pool["initial"], "order"),
                            generic=choose(pool["generic"]),
                            feedback=choose(pool["feedback"]),
                            authored_contract=(CONTRACT[family] if budget == "all" else
                                               CONTRACT[family][:budget]))
            # The literal-snapshot control omits the model method's benign filtering.
            raw = infer(family, development)
            selected["snapshot_unfiltered"] = raw if budget == "all" else raw[:budget]
            observation = lookup(job)
            results[job["id"]] = {key: evaluate(rules, observation) | dict(rules=rules)
                                  for key, rules in selected.items()}
        totals = {}
        for method in next(iter(results.values())):
            count = Counter()
            wins = Counter()
            detail = Counter()
            for row in results.values():
                for key, value in row[method].items():
                    if type(value) is int:
                        count[key] += value
                wins[(row[method]["killed"] > row["single"]["killed"]) -
                     (row[method]["killed"] < row["single"]["killed"])] += 1
                detail.update(row[method]["detected"])
            totals[method] = dict(count) | {"vs_single": {k: wins[k] for k in (1,0,-1)},
                                          "by_mechanism_detected": dict(detail)}
        per_method[str(budget)] = results
        sums[str(budget)] = totals
        print(budget, {name: (q["clean"], q["benign_pass"], q["benign_total"], q["killed"], q["total"])
                       for name,q in totals.items()}, flush=True)
    token_table = {}
    for name, stages in dict(single=["initial"], generic=["initial","generic"], feedback=["initial","feedback"]).items():
        calls = [record["calls"][stage] for record in candidates for stage in stages]
        token_table[name] = dict(calls=len(calls), tokens=sum(x["tokens"] for x in calls))
    prior.save(HERE / "summary.json", dict(budgets=sums, cost=token_table))
    prior.save(HERE / "pair_results.json", per_method)


if __name__ == "__main__":
    jobs = prior.read(HERE / "plan.json")
    mode = sys.argv[1]
    if mode == "calibrate":
        assert not (HERE / "frozen_parameters.json").is_file()
        calibration(jobs)
    elif mode == "score":
        score_holdout(jobs)
