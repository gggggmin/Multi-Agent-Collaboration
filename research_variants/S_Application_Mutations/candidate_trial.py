"""Compare one-call generation, generic revision and mutation-feedback revision."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import sys

from measure_store import FAMILIES, HERE, ORACLE, read, save
import common_m

common_m.HERE = HERE
LIMIT = 3
TASKS = {
    "catalog": ("设置商品最低价。应识别筛选条件，首屏应返回符合条件的商品，核对商品卡价格、"
                "结果数量与卡片链接的一致性。已知有符合价格下限的商品。"),
    "search": ("用已知可命中的关键词搜索商品。标题与关键词应对应，返回相关商品，"
               "列表卡片展示价格，商品链接可以打开正确的详情，卡片价格应与详情一致。"),
    "checkout": ("游客加入两款不同价商品各一件后打开结算预览。检查结算摘要保留两款商品，"
                 "商品数量与行金额对应各自商品，小计与合计正确，显示美元。无运费、优惠或税。"),
}
FIELDS = {
    "nonempty": "至少有一条可见商品结果",
    "filter_visible": "最低价筛选标记可见",
    "under_floor": "实际显示的价格均不低于设置的门槛",
    "count_consistent": "显示总数不少于当前可见商品数且有无结果一致",
    "unique_links": "当前显示商品卡链接没有重复",
    "all_prices": "每张可见卡都显示价格且存在可见卡",
    "query_heading": "搜索标题显示本次输入的关键词",
    "all_titles_relevant": "至少一条结果且可见标题均与关键词相关",
    "first_link_matches": "第一张卡的链接打开的商品详情标题匹配",
    "first_price_matches": "第一张卡价格与链接所指详情的显示价格一致",
    "both_items_present": "结算摘要存在两个预先加入的目标商品",
    "quantities_match": "两款商品的件数分别等于加入数量",
    "line_amounts_match": "两款商品的行金额分别符合单价乘件数",
    "subtotal_matches": "页面小计等于两款商品价格之和",
    "total_matches": "页面合计符合无优惠、无税、无运费条件",
    "currency_matches": "合计的币种等于 USD",
}
BASE_PROMPT = """你为本地商城业务测试编写独立断言，每个字段是已绑定的可执行布尔谓词。
使用允许字段和业务需求，按优先级输出 3 至 5 个候选，每项含 field 和 expected。
最多选择前三个不同字段作为提交的测试。格式 JSON {"checks":[{"field":"字段名","expected":true}]}。"""
REVISION = """追加首轮尚未想到的独立断言。输出 JSON {"checks":[{"field":"字段名","expected":true}]}。
按最重要的缺失业务检查排序。每个候选应至少利用一个未在首轮候选池出现的字段。
如果首轮已覆盖该字段，即使优先级不同也无需再次提出。"""
FEEDBACK = REVISION + """
你还能看到开发样本的正常与故障业务观察。未被首轮候选检出的故障优先。
开发变异只是指导线索，请补充符合需求且能推广到其它输入的检查。"""


def ask(stage, prompt, payload):
    result = common_m.ask(stage, prompt, payload, 460)
    return result["result"], dict(id=result["request_id"], tokens=result["usage"]["total_tokens"])


def normalize(response, family):
    candidates = response.get("checks") if isinstance(response, dict) else None
    checks = []
    taken = set()
    for row in candidates[:5] if isinstance(candidates, list) else ():
        if not isinstance(row, dict):
            continue
        field, expected = row.get("field"), row.get("expected")
        if not isinstance(field, str) or field not in ORACLE[family] or field in taken or type(expected) is not bool:
            continue
        checks.append((field, expected))
        taken.add(field)
    return checks


def passes(checks, observed):
    return bool(checks) and all(observed[field] == expected for field, expected in checks)


def evaluate(checks, row):
    clean = passes(checks, row["control"])
    return dict(clean=clean, detected=[name for name, observed in row["mutants"].items()
                                      if clean and not passes(checks, observed)])


def fit(pool, dev):
    valid = [ck for ck in pool if all(passes([ck], row["control"]) for row in dev)]
    cover = [{(row["job"]["id"], name) for row in dev for name in evaluate([ck], row)["detected"]} for ck in valid]
    chosen, detected = [], set()
    while len(chosen) < min(LIMIT, len(valid)):
        index = max((i for i in range(len(valid)) if i not in chosen),
                    key=lambda i: (len(cover[i] - detected), -i))
        chosen.append(index)
        detected |= cover[index]
    return [valid[i] for i in chosen]


def trial(pair):
    row, dev = pair
    job = row["job"]
    family = job["family"]
    path = HERE / "rows" / f"{job['id']}.json"
    if path.exists():
        assert read(path)["job"] == job
        return
    fixture = {"catalog": {"floor_dollars": job["floor"]},
               "search": {"phrase": job["term"]},
               "checkout": {"items": [p[1] for p in job["products"]]}}[family]
    payload = dict(requirement=TASKS[family], fixture=fixture,
                   fields={field: FIELDS[field] for field in ORACLE[family]})
    initial, first_call = ask("initial", BASE_PROMPT, payload)
    start = normalize(initial, family)
    selected = start[:LIMIT]
    guidance = []
    for item in dev:
        options = {name: dict(changed_fields=[field for field, value in mutated.items()
                                             if item["control"][field] != value],
                              detected_by_first_three=name in evaluate(selected, item)["detected"],
                              detected_by_initial_pool=name in evaluate(start, item)["detected"])
                   for name, mutated in item["mutants"].items()}
        guidance.append(dict(normal_fields=item["control"], developer_probes=options))
    arms = {}
    def record(method, chosen, calls, offered, novel):
        arms[method] = evaluate(chosen, row) | dict(checks=chosen, calls=calls, offered=offered, novel=novel)
    record("single", selected, [first_call], start, [])
    record("pool_only", fit(start, dev), [first_call], start, [])
    for method, prompt, extra in (
        ("generic", REVISION, {}),
        ("feedback", FEEDBACK, {"development_evidence": guidance}),
    ):
        response, call = ask(method, prompt, payload | dict(previous=start) | extra)
        already = {item[0] for item in start}
        novel = [item for item in normalize(response, family) if item[0] not in already]
        pool = start + novel
        record(method, fit(pool, dev), [first_call, call], pool, novel)
    save(path, dict(job=job, arms=arms, guidance=guidance, available=list(row["mutants"])))
    print(job["id"], {name: len(arm["detected"]) for name, arm in arms.items()}, flush=True)


def summary():
    rows = [read(path) for path in sorted((HERE / "rows").glob("*.json"))]
    assert len(rows) == 18
    report = {}
    for name in ("single", "pool_only", "generic", "feedback"):
        stats = defaultdict(int)
        families = defaultdict(lambda: defaultdict(int))
        mechanisms = defaultdict(lambda: defaultdict(int))
        changes = defaultdict(int)
        for row in rows:
            key = row["job"]["id"]
            candidate = row["arms"][name]
            observed = read(HERE / "observations" / f"{key}.json")
            assert evaluate(candidate["checks"], observed) == {
                "clean": candidate["clean"], "detected": candidate["detected"]}
            assert len(candidate["checks"]) <= LIMIT
            killed = set(candidate["detected"])
            base = set(row["arms"]["single"]["detected"])
            initial_pool = set(evaluate(row["arms"]["single"]["offered"], observed)["detected"])
            initial_fields = {check[0] for check in row["arms"]["single"]["offered"]}
            new_used = [check for check in candidate["checks"] if check[0] not in initial_fields]
            absent = set(evaluate(new_used, observed)["detected"])
            stats["clean"] += candidate["clean"]
            stats["killed"] += len(killed)
            stats["faults"] += len(row["available"])
            stats["cost"] += sum(call["tokens"] for call in candidate["calls"])
            stats["calls"] += len(candidate["calls"])
            stats["new_fields_offered"] += len(candidate["novel"])
            stats["new_fields_selected"] += len(new_used)
            stats["new_kills_outside_raw_first_pool"] += len(killed.intersection(absent) - initial_pool)
            changes["won" if len(killed) > len(base) else "lost" if len(killed) < len(base) else "tied"] += 1
            family = families[row["job"]["family"]]
            family["clean"] += candidate["clean"]
            family["killed"] += len(killed)
            family["faults"] += len(row["available"])
            for mechanism in row["available"]:
                mechanisms[mechanism]["total"] += 1
                mechanisms[mechanism]["detected"] += mechanism in killed
        report[name] = dict(stats=stats, families=families, mechanisms=mechanisms, versus_single=changes)
    remote = [read(path) for path in (HERE / "calls").glob("*/*.json")]
    save(HERE / "summary.json", dict(results=report, unique_responses=len({row["request_id"] for row in remote}),
                                   actual_tokens=sum(row["usage"]["total_tokens"] for row in remote)))
    print({name: dict(arm["stats"]) for name, arm in report.items()}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        all_rows = [read(path) for path in sorted((HERE / "observations").glob("*.json"))]
        assert len(all_rows) == 24
        dev = {family: [row for row in all_rows if row["job"]["family"] == family and
                        row["job"]["split"] == "development"] for family in FAMILIES}
        assert all(len(items) == 2 for items in dev.values())
        work = [(row, dev[row["job"]["family"]]) for row in all_rows if row["job"]["split"] == "holdout"]
        assert len(work) == 18
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(trial, work))
    summary()
