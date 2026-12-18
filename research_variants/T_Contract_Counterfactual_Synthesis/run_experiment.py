"""Run the T-version CG-COS (Contract-Grounded Counterfactual Oracle Synthesis) experiment.

Usage:
  python -X utf8 -B run_experiment.py freeze     # Freeze prior SHA-256 manifest
  python -X utf8 -B run_experiment.py pilot      # Run 8 workflows (1 holdout per family)
  python -X utf8 -B run_experiment.py run        # Run all 40 holdout workflows
  python -X utf8 -B run_experiment.py summarize  # Compute full summary, CIs, and budget sensitivity
  python -X utf8 -B run_experiment.py verify     # Verify prior SHA-256 manifest
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
import json
import random
import sys

from dataset import (
    FAMILIES, FIELDS_DESC, GOLD_REQUIREMENT, HERE, M_DIR, REFS_DESC,
    evaluate_record, load_corpus, load_records, normalize_checks,
    prior_manifest, read_json, save_json,
)
from probes import filter_clean, select_joint, summarize_surviving_probes

sys.path.insert(0, str(M_DIR))
import common_m  # noqa: E402

common_m.HERE = HERE

PRIMARY_BUDGET = 5
BUDGETS = (3, 4, 5)
ARM_NAMES = ("single", "lexical_rag", "rerank_c", "generic_rev", "counterfactual_a", "cg_cos")

WRITE_INITIAL = """你是 Web 自动化测试工程师。根据给定的用户测试任务与页面可观测字段，编写该测试用例所需的关键结构化业务断言。
只返回合法 JSON：{"checks":[{"field":"字段名","op":"eq","value":true}]} 或 {"checks":[{"field":"字段名","op":"eq","ref":"参考量名"}]}。
要求：
1. field 必须取自输入 allowed_fields；op 仅支持 eq、ne、gt、ge、lt、le（非整数字段仅支持 eq、ne）。
2. 与输入数据或前置状态绑定的金额、数量、链接优先使用 ref（取自 references），不要同时写 ref 和 value。
3. 请像编写实际回归测试一样，按重要性输出你认为必要的关键断言（通常 2 至 4 项），不要堆砌无关检查。
4. 金额单位为美分；不要生成脚本代码。"""

RERANK_PROMPT = """将给出的电商系统需求条款按对当前测试任务的直接适用性从高到低重排序。
任务描述可能使用近义词或口语表达。只返回 JSON：{"order":["R01","R02",...]}，编号必须全部来自输入。
优先选择操作意图与前置条件最吻合的需求条款。"""

GENERIC_REV_PROMPT = """你是 Web 自动化测试审查专家。请审查已有候选断言，思考是否遗漏了重要的业务验收点或存在过于宽松的比较条件。
只返回需要补充的新断言或更严格的断言（不要重复已有完全相同的断言），格式 JSON：{"checks":[...]}。
field 取自 allowed_fields，ref 取自 references，op 仅支持 eq、ne、gt、ge、lt、le。"""

COUNTERFACTUAL_REV_PROMPT = """你是 Web 自动化测试精炼专家。系统在开发样本的正常页面观测上运行了通用反事实扰动探针（如布尔取反、整数边界 ±1/±100/0 扰动、链接篡改），并找出了当前断言集未能拦截的存活扰动（surviving_counterfactual_probes）。
请结合业务任务与（如有）系统需求契约，针对以下两类缺口定向补充断言：
1. uncovered_fields 中属于该业务应验证、但首轮完全未检查的字段；
2. weak_comparator_fields 中比较算子过于宽松（如仅查 >0 而未查精确相等或边界）的字段，请改用精确 ref 或严格边界条件。
只返回需要新增或强化的断言，格式 JSON：{"checks":[...]}。不要重复已有完全相同的断言，不要编造不存在的字段或参考量。"""


def ask_llm(stage, system_prompt, payload, max_tokens=550):
    rec = common_m.ask(stage, system_prompt, payload, cap=max_tokens)
    return rec["result"], dict(
        id=rec["request_id"],
        tokens=rec["usage"]["total_tokens"],
        stage=stage,
    )


def lexical_rank(corpus, query):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    mat = vec.fit_transform(doc["body"] for doc in corpus)
    scores = (mat @ vec.transform([query]).T).toarray().ravel()
    order = sorted(range(len(corpus)), key=lambda i: (-scores[i], i))
    return [dict(corpus[i], lexical_score=float(scores[i])) for i in order]


def select_by_order_distinct(pool, dev_records, budget):
    """For non-probe baselines: keep clean checks in model order, preferring distinct fields first."""
    valid = filter_clean(pool, dev_records)
    chosen, seen_fields = [], set()
    for ck in valid:
        if len(chosen) >= budget:
            break
        if ck["field"] not in seen_fields:
            chosen.append(ck)
            seen_fields.add(ck["field"])
    if len(chosen) < budget:
        for ck in valid:
            if len(chosen) >= budget:
                break
            if ck not in chosen:
                chosen.append(ck)
    return chosen


def run_one(args):
    record, dev_records, corpus = args
    fam = record["family"]
    out_path = HERE / "rows" / f"{record['id']}.json"
    if out_path.exists():
        cached = read_json(out_path)
        if cached.get("id") == record["id"] and set(cached.get("arms", {})) == set(ARM_NAMES):
            return cached

    base_payload = dict(
        task=record["task"],
        allowed_fields=FIELDS_DESC[fam],
        references=REFS_DESC[fam],
    )

    # 1. single (B1)
    raw_single, call_single = ask_llm("single", WRITE_INITIAL, base_payload)
    pool_single = normalize_checks(raw_single, fam)

    # 2. lexical_rag (B2) & 3. rerank_c (B3)
    ranked = lexical_rank(corpus, record["task"])
    top8 = [dict(id=d["id"], name=d["name"], body=d["body"]) for d in ranked[:8]]
    lex_top2 = top8[:2]
    raw_lex, call_lex = ask_llm("lexical_rag", WRITE_INITIAL, base_payload | dict(requirements=lex_top2))
    pool_lex = normalize_checks(raw_lex, fam)

    raw_rerank, call_rerank = ask_llm("rerank", RERANK_PROMPT, dict(task=record["task"], documents=top8), max_tokens=200)
    by_id = {d["id"]: d for d in top8}
    order = raw_rerank.get("order", []) if isinstance(raw_rerank, dict) else []
    ordered_ids = list(dict.fromkeys(k for k in order if isinstance(k, str) and k in by_id))
    ordered_ids.extend(k for k in by_id if k not in ordered_ids)
    rerank_top2 = [by_id[k] for k in ordered_ids[:2]]

    raw_rerank_gen, call_rerank_gen = ask_llm(
        "rerank_c", WRITE_INITIAL, base_payload | dict(requirements=rerank_top2)
    )
    pool_rerank = normalize_checks(raw_rerank_gen, fam)

    # 4. generic_rev (B4: control for 2 LLM calls without counterfactual probes)
    raw_gen_rev, call_gen_rev = ask_llm(
        "generic_rev",
        GENERIC_REV_PROMPT,
        base_payload | dict(existing_checks=pool_single),
    )
    add_gen_rev = [ck for ck in normalize_checks(raw_gen_rev, fam) if ck not in pool_single]
    pool_gen_rev = pool_single + add_gen_rev

    # 5. counterfactual_a (B5: generic counterfactual probes only, no contract retrieval)
    probe_diag_a = summarize_surviving_probes(pool_single, dev_records)
    raw_cf_a, call_cf_a = ask_llm(
        "counterfactual_a",
        COUNTERFACTUAL_REV_PROMPT,
        base_payload | dict(existing_checks=pool_single, surviving_counterfactual_probes=probe_diag_a),
    )
    add_cf_a = [ck for ck in normalize_checks(raw_cf_a, fam) if ck not in pool_single]
    pool_cf_a = pool_single + add_cf_a

    # 6. cg_cos (Ours: reranked contracts + generic counterfactual probes + joint selection)
    probe_diag_ours = summarize_surviving_probes(pool_rerank, dev_records)
    raw_ours, call_ours = ask_llm(
        "cg_cos",
        COUNTERFACTUAL_REV_PROMPT,
        base_payload | dict(
            requirements=rerank_top2,
            existing_checks=pool_rerank,
            surviving_counterfactual_probes=probe_diag_ours,
        ),
    )
    add_ours = [ck for ck in normalize_checks(raw_ours, fam) if ck not in pool_rerank]
    pool_ours = pool_rerank + add_ours

    def build_arm(pool, calls, use_joint):
        by_budget = {}
        for b in BUDGETS:
            chosen = select_joint(pool, dev_records, b) if use_joint else select_by_order_distinct(pool, dev_records, b)
            ev = evaluate_record(chosen, record)
            by_budget[str(b)] = dict(checks=chosen, clean=ev["clean"], detected=ev["detected"], total=ev["total"])
        return dict(
            pool=pool,
            calls=calls,
            by_budget=by_budget,
        )

    arms = dict(
        single=build_arm(pool_single, [call_single], use_joint=False),
        lexical_rag=build_arm(pool_lex, [call_lex], use_joint=False),
        rerank_c=build_arm(pool_rerank, [call_rerank, call_rerank_gen], use_joint=False),
        generic_rev=build_arm(pool_gen_rev, [call_single, call_gen_rev], use_joint=False),
        counterfactual_a=build_arm(pool_cf_a, [call_single, call_cf_a], use_joint=True),
        cg_cos=build_arm(pool_ours, [call_rerank, call_rerank_gen, call_ours], use_joint=True),
    )

    row = dict(
        id=record["id"],
        source=record["source"],
        family=fam,
        index=record["index"],
        task=record["task"],
        total_mutants=len(record["mutants"]),
        gold_requirement=GOLD_REQUIREMENT[fam],
        lexical_top2=[d["name"] for d in lex_top2],
        lexical_hit=GOLD_REQUIREMENT[fam] in [d["name"] for d in lex_top2],
        rerank_top2=[d["name"] for d in rerank_top2],
        rerank_hit=GOLD_REQUIREMENT[fam] in [d["name"] for d in rerank_top2],
        rank8_hit=GOLD_REQUIREMENT[fam] in [d["name"] for d in top8],
        arms=arms,
    )
    save_json(out_path, row)
    bkey = str(PRIMARY_BUDGET)
    brief = {k: f"{len(arms[k]['by_budget'][bkey]['detected'])}/{record['mutants'].__len__()}" for k in ARM_NAMES}
    print(f"{record['id']:20s} {brief}", flush=True)
    return row


def bootstrap_ci(diffs, n_boot=5000, seed=20261216):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return dict(
        mean_pp=round(mean(diffs) * 100, 2),
        ci95_low_pp=round(means[int(0.025 * n_boot)] * 100, 2),
        ci95_high_pp=round(means[int(0.975 * n_boot)] * 100, 2),
        wins=sum(1 for d in diffs if d > 0),
        ties=sum(1 for d in diffs if d == 0),
        losses=sum(1 for d in diffs if d < 0),
    )


def summarize():
    row_files = sorted((HERE / "rows").glob("*.json"))
    rows = [read_json(p) for p in row_files]
    assert rows, "No rows found to summarize."
    out = dict(
        n_workflows=len(rows),
        total_mutants=sum(r["total_mutants"] for r in rows),
        retrieval=dict(
            rank8_hit=sum(1 for r in rows if r["rank8_hit"]),
            lexical_top2_hit=sum(1 for r in rows if r["lexical_hit"]),
            rerank_top2_hit=sum(1 for r in rows if r["rerank_hit"]),
        ),
        by_budget={},
    )
    for b in BUDGETS:
        bkey = str(b)
        arm_summary = {}
        rates = {}
        for arm in ARM_NAMES:
            clean = 0
            killed = 0
            total = 0
            calls = 0
            tokens = 0
            avg_checks = []
            by_fam = defaultdict(lambda: dict(workflows=0, clean=0, killed=0, total=0))
            wf_rates = []
            for r in rows:
                a = r["arms"][arm]
                res = a["by_budget"][bkey]
                clean += int(res["clean"])
                killed += len(res["detected"])
                total += res["total"]
                calls += len(a["calls"])
                tokens += sum(c["tokens"] for c in a["calls"])
                avg_checks.append(len(res["checks"]))
                wf_rates.append(len(res["detected"]) / res["total"])
                f = by_fam[r["family"]]
                f["workflows"] += 1
                f["clean"] += int(res["clean"])
                f["killed"] += len(res["detected"])
                f["total"] += res["total"]
            rates[arm] = wf_rates
            arm_summary[arm] = dict(
                clean=clean,
                killed=killed,
                total=total,
                detection_rate_pct=round(killed / total * 100, 2),
                avg_checks=round(mean(avg_checks), 2),
                logical_calls=calls,
                logical_tokens=tokens,
                by_family=dict(by_fam),
            )
        comparisons = {}
        for ref_arm in ("single", "lexical_rag", "rerank_c", "generic_rev", "counterfactual_a"):
            diffs = [o - r for o, r in zip(rates["cg_cos"], rates[ref_arm], strict=True)]
            comparisons[f"cg_cos_vs_{ref_arm}"] = bootstrap_ci(diffs)
        for ref_arm in ("single", "generic_rev"):
            diffs = [o - r for o, r in zip(rates["counterfactual_a"], rates[ref_arm], strict=True)]
            comparisons[f"counterfactual_a_vs_{ref_arm}"] = bootstrap_ci(diffs)
        out["by_budget"][bkey] = dict(arms=arm_summary, paired_comparisons=comparisons)

    call_files = list((HERE / "calls").glob("*/*.json"))
    unique_ids = {}
    for p in call_files:
        rec = read_json(p)
        unique_ids[rec["request_id"]] = rec["usage"]["total_tokens"]
    out["archived_unique_calls"] = len(unique_ids)
    out["archived_actual_tokens"] = sum(unique_ids.values())
    save_json(HERE / "summary.json", out)

    print(f"\n=== Summary ({out['n_workflows']} workflows, {out['total_mutants']} holdout faults) ===")
    print(f"Retrieval Top-2 Hit: lexical={out['retrieval']['lexical_top2_hit']}/{out['n_workflows']}, "
          f"rerank={out['retrieval']['rerank_top2_hit']}/{out['n_workflows']} "
          f"(Top-8={out['retrieval']['rank8_hit']}/{out['n_workflows']})")
    for b in BUDGETS:
        bkey = str(b)
        print(f"\n--- Budget B={b} ---")
        for arm in ARM_NAMES:
            s = out["by_budget"][bkey]["arms"][arm]
            print(f"  {arm:18s}: clean={s['clean']:2d}/{out['n_workflows']}  "
                  f"killed={s['killed']:3d}/{s['total']} ({s['detection_rate_pct']:5.2f}%)  "
                  f"avg_chk={s['avg_checks']:.2f}  calls={s['logical_calls']:3d}  tokens={s['logical_tokens']}")
        print("  Paired CIs (percentage points):")
        for label, ci in out["by_budget"][bkey]["paired_comparisons"].items():
            print(f"    {label:30s}: {ci['mean_pp']:+6.2f} pp  95% CI [{ci['ci95_low_pp']:+6.2f}, {ci['ci95_high_pp']:+6.2f}]  "
                  f"W/T/L={ci['wins']}/{ci['ties']}/{ci['losses']}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "summarize"
    if mode == "freeze":
        manifest_path = HERE / "prior_sha256.json"
        if not manifest_path.exists():
            save_json(manifest_path, prior_manifest())
        print("Frozen prior_sha256.json:", len(read_json(manifest_path)), "files")
        return
    if mode == "verify":
        before = read_json(HERE / "prior_sha256.json")
        after = prior_manifest()
        missing = [k for k, v in before.items() if after.get(k) != v]
        assert not missing, f"Integrity mismatch: {missing[:5]}"
        print(len(before), "historical files verified intact.")
        return

    by_family = load_records()
    corpus = load_corpus()
    if mode == "pilot":
        work = [(by_family[fam]["holdout"][0], by_family[fam]["dev"], corpus) for fam in FAMILIES]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run_one, work))
        summarize()
    elif mode == "run":
        work = [
            (rec, by_family[fam]["dev"], corpus)
            for fam in FAMILIES
            for rec in by_family[fam]["holdout"]
        ]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(run_one, work))
        summarize()
    elif mode == "summarize":
        summarize()
    else:
        raise SystemExit(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
