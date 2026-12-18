"""Compare mutation feedback, candidate search, and requirement retrieval."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
import random
import sys

from capture import HERE, VARIANTS, common_m, read, save
from mutation import LIMIT, SCHEMA, candidate_matrix, evaluate, exact, greedy, mcts, normalize

BASE = HERE / "A_Mutation_Feedback"
SEARCH = HERE / "B_Candidate_Search"
RAG = HERE / "C_Requirement_Evidence"
common_m.HERE = HERE
QUERIES = {
    "increase": (
        "顾客在购物袋里多买一件相同货品。确认点击之后发生的变化。",
        "两种货品已经放进采购篮，买家只给其中一种多加一份。设计校验。",
        "消费者用加号把购物袋里某个货品从一份改成两份，哪些现象值得验证？",
        "已有两款在篮子里。选中一款再添一份，走完这个场景后需要断言什么？",
        "在订单预览之前，把其中一款的购买件数向上调一档。",
        "买家在购物篮明细里给一个既有条目加码，验证业务结果。",
    ),
    "remove": (
        "顾客准备下单前不想买其中一款，点击移除。设计断言。",
        "从购物袋里划掉一个货品，仍有一款商品保留。",
        "买家把订单预备清单里的一个条目撤掉，需要核验哪些可见结果？",
        "购物篮原本装有两款货品，顾客不再购买选中的那款。",
        "买家点击某条购物袋明细旁的移除按钮，请验证后果。",
        "两种货品待购，结算前从列表中剔除其中一种。",
    ),
    "hit": (
        "在放大镜入口输入一个已知货品名称中的单词，验证页面反馈。",
        "买家用查找栏定位目录中确定存在的货品。",
        "给出一条能找到对应货品的查询，验证返回条目的业务信息。",
        "目录中已经录入一款货品。顾客通过检索框找它。",
        "顾客输入已知名称的片段，希望从匹配列表中找到目标。",
        "用户凭记住的名称片段查找店铺在售货品，请验证界面结果。",
    ),
    "miss": (
        "顾客在放大镜入口里输入一个库存中完全没有的名称，验证反馈。",
        "把一个随机字符串提交到查找栏，目录中没有对应货品。",
        "当查找词匹配不到任何商品时，确认结果页应该是什么样子。",
        "买家输入拼错的名称，确定目录里不存在匹配项。",
        "使用一串从未出现在货品标题里的字符做查询，验证页面。",
        "用户试图在目录里检索虚构货品，设计针对无匹配的检查。",
    ),
}
GOLD = {"increase": "增加购物车商品数量", "remove": "删除购物车商品",
        "hit": "关键词搜索商品", "miss": "搜索不存在的关键词"}
WRITE = """生成 Spree Web 测试的候选原子断言。只返回 {"checks":[{"field":"字段","op":"eq","value":1}]}。返回 6 至 10 项有用候选，按其对用户任务的重要程度排序。field 和 ref 必须取自输入白名单。op 支持 eq、gt、ge、lt、le，非整数字段只支持 eq。对于与测试数据绑定的金额、URL、原数量优先用 {"field":"...","op":"eq","ref":"..."}，不能同时给 ref 和 value。用业务任务推导预期，不可从页面当前实际结果复制答案。只使用有依据的断言。不要生成脚本。"""
GUIDED = WRITE + """已有候选经过开发样本测试。根据仍未检出的业务故障补充有效断言。不要复述已有候选，也不要写死某个开发样本的值。"""
RERANK = """将给出的 Spree 需求候选按对当前测试任务的直接适用性重排序。任务可能用近义词表达。返回 JSON {"order":["需求编号", "..."]}，只能使用输入中的需求编号。优先找操作相同且前置条件匹配的需求。"""


def ask(role, prompt, payload, cap=650):
    request = common_m.ask(role, "请返回有效的 JSON。\n" + prompt, payload, cap)
    return request["result"], dict(id=request["request_id"], model=request["model"], **request["usage"])


def docs():
    requirements = read(VARIANTS / "M_P0" / "drafts.json")
    corpus = []
    for group in requirements:
        for row in group["requirements"]:
            corpus.append(dict(id=f"R{len(corpus)+1:02d}", name=row["name"],
                               body="\n".join(row[k] for k in ("name", "pre", "step", "expected"))))
    assert len(corpus) == 47
    return corpus


def lexical_rank(corpus, query):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    matrix = vectorizer.fit_transform(row["body"] for row in corpus)
    values = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    return [dict(corpus[i], lexical_score=float(values[i]))
            for i in sorted(range(len(corpus)), key=lambda i: (-values[i], i))]


def check_list(result, family):
    return normalize(result, family)


def by_index(pool, indices):
    return [pool[i] for i in indices]


def report_arm(destination, name, checks, responses, record, dev):
    _, heldout = evaluate(checks, [record], development=False)
    _, development = evaluate(checks, dev, development=True)
    arm = dict(name=name, checks=checks, heldout=heldout[0], development=development,
               responses=responses)
    save(destination / "rows" / f"{record['job']['id']}_{name}.json", arm)
    return arm


def prepare_input(job):
    family = job["family"]
    refs = dict(prior_target_qty="目标货品原件数", prior_other_qty="另一货品原件数",
                unchanged_total="操作前总价", incremented_target_qty="目标原件数加一",
                increase_total="按目标加购一件后的两款商品单价和应购数量计算的总价",
                remaining_other_total="另一货品单价乘其原件数", target_unit_cents="目标商品单价")
    return dict(task=QUERIES[family][job["index"]],
                allowed_fields=SCHEMA[family],
                references=refs if family in ("increase", "remove") else
                    {"target_path": "若匹配，目录中目标货品的已知链接"},
                field_notes="金额为美分。购物篮有目标和另一款商品，无运费、税费、折扣。"
                            "搜索相关性按名称与词匹配，target 指预期查找的货品。")


def run_case(item):
    record, dev, corpus = item
    job, family = record["job"], record["job"]["family"]
    payload = prepare_input(job)
    raw, calls = ask("base", WRITE, payload)
    candidates = check_list(raw, family)
    pool, coverage = candidate_matrix(candidates, dev)
    baseline = pool[:LIMIT]
    rows = [report_arm(BASE, "llm", baseline, [calls], record, dev),
            report_arm(BASE, "greedy_no_feedback", by_index(pool, greedy(coverage)), [calls], record, dev)]
    dev_outcomes = rows[1]["development"]
    surviving_names = sorted({name for row in dev_outcomes for name in row["mutants"]
                              if name not in row["detected"]})
    revised, revise_call = ask("feedback", GUIDED, payload | dict(
        already_proposed=pool, remaining_fault_types=surviving_names))
    control, control_call = ask("generic_revision", WRITE + " 请从不同角度提出第二组候选。", payload |
                                dict(already_proposed=pool))
    for branch, additions, call in (("feedback", revised, revise_call),
                                    ("generic_revision", control, control_call)):
        full = pool + [check for check in check_list(additions, family) if check not in pool]
        full_pool, full_matrix = candidate_matrix(full, dev)
        rows.append(report_arm(BASE, branch, by_index(full_pool, greedy(full_matrix)), [calls, call], record, dev))
        if branch == "feedback":
            candidates_for_search = full_pool
            matrix_for_search = full_matrix
    save(SEARCH / "rows" / f"{job['id']}_matrix.json", [
         dict(assertion=check, coverage=sorted(covered))
         for check, covered in zip(candidates_for_search, matrix_for_search, strict=True)])
    for name, choice in (
        ("greedy", greedy(matrix_for_search)),
        ("mcts", mcts(matrix_for_search, job["index"])),
        ("exact", exact(matrix_for_search)),
    ):
        rows.append(report_arm(SEARCH, name, by_index(candidates_for_search, choice),
                               [calls, revise_call], record, dev))

    ranked = lexical_rank(corpus, payload["task"])
    presented = [{key: doc[key] for key in ("id", "name", "body")} for doc in ranked[:8]]
    reranked, rerank_call = ask("rerank", RERANK, dict(task=payload["task"], documents=presented))
    allowed = {doc["id"]: doc for doc in presented}
    order = reranked.get("order", []) if isinstance(reranked, dict) else []
    ids = list(dict.fromkeys(k for k in order if isinstance(k, str) and k in allowed))
    ids.extend(k for k in allowed if k not in ids)
    for name, selected, prior_calls in (
        ("lexical", presented[:2], []),
        ("semantic_rerank", [allowed[key] for key in ids[:2]], [rerank_call]),
    ):
        response, generation_call = ask("evidence", WRITE, payload | dict(requirements=selected))
        available, _ = candidate_matrix(check_list(response, family), dev)
        row = report_arm(RAG, name, available[:LIMIT], prior_calls + [generation_call], record, dev)
        row.update(retrieved=[doc["name"] for doc in selected],
                   retrieved_gold=any(doc["name"] == GOLD[family] for doc in selected),
                   rank8=[doc["name"] for doc in presented])
        save(RAG / "rows" / f"{job['id']}_{name}.json", row)
        rows.append(row)
    print(job["id"], " ".join(f"{r['name']}={len(r['heldout']['detected'])}" for r in rows), flush=True)


def bootstrap(diffs):
    randomizer = random.Random(641)
    values = []
    for _ in range(5000):
        values.append(mean(randomizer.choices(diffs, k=len(diffs))))
    return [round(value, 4) for value in (mean(diffs), sorted(values)[125], sorted(values)[4874])]


def summary(out, names):
    holdout = [job["id"] for job in read(HERE / "plan.json") if job["split"] == "heldout"]
    arms = {
        name: {key: read(out / "rows" / f"{key}_{name}.json") for key in holdout}
        for name in names
    }
    results = {}
    for name, items in arms.items():
        assert len(items) == 16 and all(r["name"] == name and r["heldout"]["id"] == key
                                        for key, r in items.items())
        by_family = defaultdict(Counter)
        for r in items.values():
            holdout = r["heldout"]
            counts = by_family[holdout["id"].rsplit("_",1)[0]]
            counts.update(dict(control_pass=int(holdout["clean"]), killed=len(holdout["detected"]),
                               mutants=len(holdout["mutants"]), workflows=1))
        per_row = [r["heldout"] for r in items.values()]
        results[name] = dict(clean=sum(r["clean"] for r in per_row),
            killed=sum(len(r["detected"]) for r in per_row), mutants=sum(len(r["mutants"]) for r in per_row),
            tokens=sum(call["total_tokens"] for r in items.values() for call in r["responses"]),
            calls=sum(len(r["responses"]) for r in items.values()), by_family=by_family,
            development_kills=sum(len(d["detected"]) for r in items.values() for d in r["development"]))
        if out == RAG:
            results[name]["retrieval_hit"] = sum(r["retrieved_gold"] for r in items.values())
    baseline = arms[names[0]]
    for name in names[1:]:
        deltas = []
        for key, r in arms[name].items():
            first, second = baseline[key]["heldout"], r["heldout"]
            assert first["mutants"] == second["mutants"]
            deltas.append((len(second["detected"]) - len(first["detected"])) / len(first["mutants"]))
        results[name]["paired_workflow_delta_mean_ci"] = bootstrap(deltas)
        results[name]["win_tie_loss"] = [sum(d > 0 for d in deltas), sum(d == 0 for d in deltas),
                                         sum(d < 0 for d in deltas)]
    save(out / "summary.json", results)
    print(out.name, results, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        rows = [read(HERE / "observations" / (job["id"] + ".json")) for job in read(HERE / "plan.json")]
        corpus = docs()
        invalid = [(row["job"]["id"], row["mismatches"]) for row in rows if row["mismatches"]]
        if invalid:
            raise ValueError(f"Reference controls do not pass: {invalid}")
        pairs = [(row, [d for d in rows if d["job"]["family"] == row["job"]["family"] and
                        d["job"]["split"] == "development"], corpus)
                 for row in rows if row["job"]["split"] == "heldout"]
        assert len(pairs) == 16 and all(len(dev) == 2 for _, dev, _ in pairs)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run_case, pairs))
    summary(BASE, ("llm", "greedy_no_feedback", "generic_revision", "feedback"))
    summary(SEARCH, ("greedy", "mcts", "exact"))
    summary(RAG, ("lexical", "semantic_rerank"))
