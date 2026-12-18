"""Evaluate frozen A selection and live text revision with trained PPO."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import random
from statistics import mean
import sys
from threading import Lock

from capture_trials import HERE, Q, VARIANTS, read, save
from methods import FIELDS, LIMIT, REFERENCES, REQUIREMENTS, evaluate, matrix, normalize, select
import common_m
from framework.rl.generation_controller import GenerationController
from framework.rl.safe_generation_env import SafeGenerationEnv

common_m.HERE = HERE
MODELS = VARIANTS / "Final_Thesis_Suite" / "study_inno1" / "models"
PROPOSE = """请输出 JSON {"checks":[{"field":"字段","op":"eq","value":1}]}，列出 5 至 10 条按重要性排列的业务断言，每条只查一个字段。field 必须取自字段字典。数字 op 可选 eq、lt、le、gt、ge，布尔值只允许 eq。绑定测试数据时用 ref 表达期望，取自引用字典，例如 {"field":"total_cents","op":"eq","ref":"expected_subtotal"}。从需求与现有用例推导；不要用当前浏览器结果当预期。"""
FEEDBACK = PROPOSE + " 请针对开发变异尚未覆盖的行为提出遗漏断言。"
GENERIC = PROPOSE + " 请补充现有候选遗漏的行为。"
AUDIT = """返回 JSON {"issues":[{"severity":"error","type":"consistency","message":"具体问题"}]}。只检核规格明示的主要业务结果。遗漏、引用错误、虚构或错误预期为 error，非必需细节记 warning。type 用 consistency、coverage、reference、hallucination。完全合格时 issues 为空。"""
EDIT = """按审计问题和指定修订重点改写一个业务测试用例。必须给出前置、操作、可核验业务预期与准确功能名引用。仅返回 JSON {"case":{"pre":"...","step":"...","expected":"...","requirement_refs":["..."]}}。"""
COMPILE = """把最终用例明确要求检查的业务预期编译成最多三条断言，保持原意和顺序。仅使用公共字段和数据引用。不要补入最终用例没有明确要求的检查。只返回 JSON {"checks":[{"field":"字段","op":"eq","value":1}]}。op 可选 eq、gt、ge、lt、le，布尔值用 eq。测试数据引用用 ref 字段取代 value。"""
FOCUS = dict(revise_coverage="补覆盖", revise_consistency="修正一致性与审计错误",
             revise_boundary="补明确的业务边界条件", refresh_evidence="核对需求引用")
ARMS = ("model_rank", "greedy", "distinct", "generic_distinct", "safe_bc_ppo", "audit_rule")
CONTROLLER_LOCK = Lock()


def ask(role, prompt, payload):
    result = common_m.ask(role, prompt, payload, 650)
    return result["result"], dict(id=result["request_id"], tokens=result["usage"]["total_tokens"])


@lru_cache
def controller(seed, arm):
    model = MODELS / f"safe_bc_ppo_{seed}.zip" if arm == "safe_bc_ppo" else None
    control = GenerationController(model, first_safe_stop=True)
    control.env = SafeGenerationEnv({"max_iterations": 4})
    return control


def requirement_and_draft(family):
    name, pre, step, expected, weak = REQUIREMENTS[family]
    requirement = dict(name=name, pre=pre, step=step, expected=expected)
    draft = dict(pre=pre, step=step, expected=weak, requirement_refs=[name])
    return requirement, draft


def revised_assertions(job, arm, requirement, draft, schema, setup):
    req = {"requirements": [requirement], "fixture": setup}
    ctrl = controller(job["seed"], arm)
    history, calls = [], []
    case = draft.copy()
    prior_coverage = 0.0
    for round_no in range(1, 6):
        audit, call = ask("audit", AUDIT, req | dict(case=case))
        calls.append(call)
        issues = audit.get("issues") if isinstance(audit, dict) else None
        if not isinstance(issues, list) or any(not isinstance(i, dict) or
                                               i.get("severity") not in ("error", "warning") for i in issues):
            issues = [dict(severity="error", type="consistency", message="审计输出格式无效")]
        verdict = dict(issues=issues, passed=not any(issue["severity"] == "error" for issue in issues))
        with CONTROLLER_LOCK:
            decision = ctrl.decide([case], [{"func_name": requirement["name"]}], verdict, round_no, prior_coverage)
        history.append(dict(decision=decision, case=case, audit=verdict))
        if decision["gate_allows_accept"] or round_no == 5:
            break
        prior_coverage = decision["state"]["coverage"]
        payload = req | dict(case=case, issues=issues, focus=FOCUS.get(decision["action"], "修正审计问题"))
        response, call = ask("revise", EDIT, payload)
        calls.append(call)
        candidate = response.get("case") if isinstance(response, dict) else None
        if (isinstance(candidate, dict) and all(isinstance(candidate.get(field), str) and candidate[field].strip()
                                               for field in ("pre", "step", "expected"))):
            case = candidate
    accepted = decision["gate_allows_accept"]
    if not accepted:
        return [], calls, dict(accepted=False, history=history)
    response, call = ask("compile", COMPILE, schema | dict(case=case, fixture=setup))
    return normalize(response, job["family"])[:LIMIT], calls + [call], dict(accepted=True, history=history)


def run_job(item):
    row, dev = item
    job = row["job"]
    family = job["family"]
    destination = HERE / "rows" / f"{job['id']}.json"
    if destination.exists():
        assert read(destination)["job"] == job
        return
    requirement, draft = requirement_and_draft(family)
    schema = dict(fields=FIELDS[family], refs=REFERENCES[family])
    # Only prescribed fixture input leaves the local runner, never observed test answers.
    if family in ("price_floor", "clear_filter"):
        setup = dict(price_band=job["band"] if family == "clear_filter" else [job["band"][0], None])
    else:
        setup = dict(target=job["products"][0][1], other=job["products"][1][1],
                     invalid_coupon=job["coupon"] if family == "invalid_coupon" else None)
    context = schema | dict(requirement=requirement, draft=draft, fixture=setup)
    initial, direct_call = ask("propose", PROPOSE, context)
    initial = normalize(initial, family)
    first_pool, first_matrix = matrix(initial, dev)
    first = select(first_pool, first_matrix, False)
    evaluations = [evaluate(first, development, True) for development in dev]
    alive = sorted({name for result in evaluations for name in result["mutants"] if name not in result["detected"]})
    revised, feedback_call = ask("feedback", FEEDBACK, context | dict(existing=initial, surviving=alive))
    generic, generic_call = ask("generic", GENERIC, context | dict(existing=initial))
    def combine(revision):
        candidates = initial + [check for check in normalize(revision, family) if check not in initial]
        return matrix(candidates, dev)
    pool, coverage = combine(revised)
    generic_pool, generic_coverage = combine(generic)
    recorded = {}
    def add(name, checks, calls, extra=None):
        recorded[name] = evaluate(checks, row, False) | dict(checks=checks, calls=calls, revision=extra)
    add("model_rank", pool[:LIMIT], [direct_call, feedback_call])
    add("greedy", select(pool, coverage, False), [direct_call, feedback_call])
    add("distinct", select(pool, coverage, True), [direct_call, feedback_call])
    add("generic_distinct", select(generic_pool, generic_coverage, True), [direct_call, generic_call])
    for arm in ("safe_bc_ppo", "audit_rule"):
        checks, calls, trace = revised_assertions(job, arm, requirement, draft, schema, setup)
        add(arm, checks, calls, trace)
    save(destination, dict(job=job, arms=recorded, pool=pool, dev_coverage=[sorted(c) for c in coverage],
                           dev_survivors=alive))
    print(job["id"], {name: len(recorded[name]["detected"]) for name in ARMS}, flush=True)


def summary():
    rows = [read(path) for path in sorted((HERE / "rows").glob("*.json"))]
    assert len(rows) == 24
    results = {}
    for arm in ARMS:
        by_family = defaultdict(lambda: dict(clean=0, killed=0, faults=0, tokens=0, calls=0,
                                            requirement_accepted=0, revisions=0))
        by_mechanism = defaultdict(lambda: dict(killed=0, total=0))
        for row in rows:
            candidate = row["arms"][arm]
            family = row["job"]["family"]
            stats = by_family[family]
            stats["clean"] += candidate["clean"]
            stats["killed"] += len(candidate["detected"])
            stats["faults"] += len(candidate["mutants"])
            stats["tokens"] += sum(call["tokens"] for call in candidate["calls"])
            stats["calls"] += len(candidate["calls"])
            if candidate["revision"]:
                stats["requirement_accepted"] += candidate["revision"]["accepted"]
                stats["revisions"] += len(candidate["revision"]["history"])-1
            for name in candidate["mutants"]:
                task = by_mechanism[f"{family}.{name}"]
                task["killed"] += name in candidate["detected"]
                task["total"] += 1
        totals = {key: sum(stats[key] for stats in by_family.values())
                  for key in next(iter(by_family.values()))}
        results[arm] = dict(totals=totals, by_family=dict(by_family), by_mechanism=dict(by_mechanism))
    rng = random.Random(60131)
    paired = {}
    for baseline in (arm for arm in ARMS if arm != "distinct"):
        groups = defaultdict(list)
        for row in rows:
            alternate, candidate = (row["arms"][name] for name in (baseline, "distinct"))
            assert alternate["mutants"] == candidate["mutants"]
            delta = (len(candidate["detected"]) - len(alternate["detected"])) / len(candidate["mutants"])
            groups[row["job"]["family"]].append(delta)
        diffs = [d for group in groups.values() for d in group]
        choices = sorted(mean(d for group in groups.values() for d in rng.choices(group, k=len(group)))
                         for _ in range(6000))
        paired[baseline] = dict(delta_pp=100*mean(diffs), ci95_pp=[100*choices[150], 100*choices[5849]],
                                wins=sum(d > 0 for d in diffs), losses=sum(d < 0 for d in diffs),
                                ties=sum(d == 0 for d in diffs))
    actual = [read(path) for path in (HERE / "calls").glob("*/*.json")]
    save(HERE / "summary.json", dict(arms=results, paired=paired, n=len(rows),
         unique_calls=len({record["request_id"] for record in actual}),
         actual_tokens=sum(record["usage"]["total_tokens"] for record in actual)))
    print({name: result["totals"] for name, result in results.items()}, flush=True)
    print(paired, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        import torch
        torch.set_num_threads(1)
        rows = [read(path) for path in sorted((HERE / "observations").glob("*.json"))]
        eligible = [row for row in rows if row["job"]["family"] in FIELDS]
        assert len(eligible) == 32 and all(not row["mismatches"] for row in eligible), [
            (row["job"]["id"], row["mismatches"]) for row in eligible if row["mismatches"]
        ]
        development = {family: [row for row in eligible if row["job"]["family"] == family and
                                row["job"]["split"] == "development"] for family in FIELDS}
        trials = [(row, development[row["job"]["family"]]) for row in eligible if row["job"]["split"] == "holdout"]
        assert len(trials) == 24 and all(len(dev) == 2 for _, dev in trials)
        for seed in sorted({row["job"]["seed"] for row, _ in trials}):
            for arm in ("safe_bc_ppo", "audit_rule"):
                controller(seed, arm)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(run_job, trials))
    summary()
