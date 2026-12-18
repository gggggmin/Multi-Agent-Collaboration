"""Unified, leak-free loader for U, V, W, X archived candidate pools, dev signals, and holdout faults.

Reads ONLY archived JSON files and reuses each suite's exact evaluator without modifying any prior files.
"""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent

MONEY_TOKENS = (
    "price", "subtotal", "total", "amount", "cost", "shipping", "tax",
    "discount", "cents", "unit", "value_sum", "floor", "currency",
)
QTY_TOKENS = ("qty", "count", "len", "delta", "items", "quantity")
IDENTITY_TOKENS = ("id", "name", "title", "link", "path", "rows", "keys", "rate", "selected_rate", "paths")
CONTACT_TOKENS = ("email", "phone", "zip", "street", "apt", "city", "first", "last", "country")
OTHER_TOKENS = ("other", "duplicate", "irrelevant", "missing")
FINAL_PHASE_TOKENS = ("b", "reload", "after")
ARITH_TOKENS = ("add", "sub", "mul", "sum", "value_sum", "qty_sum")
MAP_TOKENS = ("map", "rows", "keys")
ORDER_TOKENS = ("asc", "desc", "ordered_rows")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prior_manifest():
    return {
        f.relative_to(VARIANTS).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(VARIANTS.rglob("*"))
        if f.is_file() and HERE not in f.parents and "__pycache__" not in f.parts
    }


def load_module_from(dir_path: Path, mod_name: str, alias: str):
    if str(dir_path) not in sys.path:
        sys.path.insert(0, str(dir_path))
    spec = importlib.util.spec_from_file_location(alias, dir_path / f"{mod_name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def ast_stats(obj):
    """Return (depth, size, tokens_set) for any structured assertion representation."""
    tokens = set()
    if isinstance(obj, dict):
        depths, sizes = [], 0
        for k, v in obj.items():
            d, s, t = ast_stats(v)
            depths.append(d)
            sizes += s
            tokens |= t
        return (1 + max(depths, default=0)), (1 + sizes), tokens
    if isinstance(obj, (list, tuple)):
        depths, sizes = [], 0
        for v in obj:
            d, s, t = ast_stats(v)
            depths.append(d)
            sizes += s
            tokens |= t
        return (1 + max(depths, default=0)), (1 + sizes), tokens
    if isinstance(obj, str):
        low = obj.lower().lstrip("@")
        tokens.add(low)
        for part in re.split(r"[^a-z0-9]+", low):
            if part:
                tokens.add(part)
        return 1, 1, tokens
    return 1, 1, tokens


def extract_structural_features(rule_obj, op_str, rhs_is_const, rhs_is_ref_or_input, phases_touched):
    """Purely domain-agnostic structural features from assertion AST (ZERO family IDs, ZERO holdout)."""
    depth, size, toks = ast_stats(rule_obj)
    has_any = lambda vocab: float(any(t in toks or any(v in t for v in vocab) for t in toks))
    return dict(
        op_eq=float(op_str == "eq"),
        op_bound=float(op_str in ("ge", "gt", "le", "lt")),
        op_contains=float(op_str == "contains"),
        rhs_const=float(rhs_is_const),
        rhs_ref_input=float(rhs_is_ref_or_input),
        is_arith=float(any(t in ARITH_TOKENS for t in toks)),
        is_map=float(any(t in MAP_TOKENS for t in toks)),
        is_order=float(any(t in ORDER_TOKENS for t in toks)),
        depth_norm=min(depth / 6.0, 1.0),
        size_norm=min(size / 15.0, 1.0),
        cross_phase=float(len(phases_touched - {"input"}) >= 2),
        touches_final=float(bool(phases_touched & set(FINAL_PHASE_TOKENS))),
        touches_input=float("input" in phases_touched or rhs_is_ref_or_input),
        role_money=has_any(MONEY_TOKENS),
        role_qty=has_any(QTY_TOKENS),
        role_identity=has_any(IDENTITY_TOKENS),
        role_contact=has_any(CONTACT_TOKENS),
        role_other=has_any(OTHER_TOKENS),
    )


def _finalize_candidates(cands):
    """Add within-pool normalized rank features (dev-only) to each candidate."""
    n = max(len(cands), 1)
    probe_counts = sorted({c["dev_probe_kills_count"] for c in cands}, reverse=True)
    rank_map = {cnt: idx for idx, cnt in enumerate(probe_counts)}
    denom = max(len(probe_counts) - 1, 1)
    for c in cands:
        c["features"]["dev_probe_rank_norm"] = 1.0 - (rank_map[c["dev_probe_kills_count"]] / denom)
        c["features"]["pool_size_inv"] = 1.0 / n
    return cands


def load_u():
    u_dir = VARIANTS / "U_Benign_Application_Validation"
    # Ensure T is on path for probes
    t_dir = VARIANTS / "T_Contract_Counterfactual_Synthesis"
    for p in (str(t_dir), str(VARIANTS / "M_P0"), str(u_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    collect_u = load_module_from(u_dir, "collect_u", "u_collect_mod")
    run_u = load_module_from(u_dir, "run_u", "u_run_mod")
    typed_u = load_module_from(u_dir, "typed_rule_probe", "u_typed_mod")
    from probes import generate_generic_probes

    jobs = read_json(u_dir / "plan.json")
    dev_by_fam = {
        fam: [read_json(u_dir / "observations" / f"{j['id']}.json")
              for j in jobs if j["family"] == fam and j["split"] == "development"]
        for fam in collect_u.CONTRACT
    }
    workflows = []
    for job in jobs:
        if job["split"] != "holdout":
            continue
        fam = job["family"]
        dev = dev_by_fam[fam]
        obs_rec = read_json(u_dir / "observations" / f"{job['id']}.json")
        cand_rec = read_json(u_dir / "candidates" / f"{job['id']}.json")
        rule_pool = [tuple(c) for c in typed_u.infer_relations(fam, dev)]
        llm_pool = [tuple(c) for c in cand_rec["initial"]]
        good_dev = run_u.positives(dev)

        # Dev generic probes (same as run_u)
        dev_probes = []
        for di, drow in enumerate(dev):
            for pid, _f, mut_obs in generate_generic_probes(drow["control"]["obs"]):
                dev_probes.append((f"{di}:{pid}", dict(obs=mut_obs, refs=drow["control"]["refs"])))
        dev_faults = [(f"{di}:{fname}", fobs) for di, drow in enumerate(dev) for fname, fobs in drow["faults"].items()]

        merged_keys = []
        seen = set()
        for src_list in (rule_pool, llm_pool):
            for ck in src_list:
                if ck not in seen and all(collect_u.check_clause(ck, g) for g in good_dev):
                    seen.add(ck)
                    merged_keys.append(ck)

        rule_set = set(rule_pool)
        llm_idx = {ck: i for i, ck in enumerate(llm_pool)}
        cands = []
        for idx, ck in enumerate(merged_keys):
            field, op, rhs = ck
            is_ref = isinstance(rhs, str) and rhs.startswith("@")
            is_const = not is_ref
            feats = extract_structural_features(ck, op, is_const, is_ref, {"b"})
            df_kills = {k for k, fobs in dev_faults if not collect_u.check_clause(ck, fobs)}
            dp_kills = {k for k, pobs in dev_probes if not collect_u.check_clause(ck, pobs)}
            feats.update(
                dev_fault_kill_rate=len(df_kills) / max(len(dev_faults), 1),
                dev_probe_kill_rate=len(dp_kills) / max(len(dev_probes), 1),
                from_rule=float(ck in rule_set),
                from_llm=float(ck in llm_idx),
                llm_rank_inv=(1.0 / (1.0 + llm_idx[ck])) if ck in llm_idx else 0.0,
            )
            clean_ok = collect_u.check_clause(ck, obs_rec["control"])
            benign_ok = all(collect_u.check_clause(ck, b) for b in obs_rec["benign"].values())
            h_kills = sorted(
                fn for fn, fobs in obs_rec["faults"].items()
                if clean_ok and not collect_u.check_clause(ck, fobs)
            )
            cands.append(dict(
                cid=f"U:{fam}:{idx}",
                repr=json.dumps(list(ck), ensure_ascii=False),
                from_rule=(ck in rule_set),
                from_llm=(ck in llm_idx),
                dev_fault_kills=sorted(df_kills),
                dev_probe_kills=sorted(dp_kills),
                dev_probe_kills_count=len(dp_kills),
                clean_ok=bool(clean_ok),
                benign_ok=bool(benign_ok),
                holdout_kills=h_kills,
                features=feats,
            ))
        workflows.append(dict(
            suite="U",
            family=f"U_{fam}",
            id=f"U_{job['id']}",
            holdout_faults=sorted(obs_rec["faults"].keys()),
            candidates=_finalize_candidates(cands),
        ))
    return workflows


def load_v():
    v_dir = VARIANTS / "V_Cross_Step_Relations"
    if str(v_dir) not in sys.path:
        sys.path.insert(0, str(v_dir))
    rel = load_module_from(v_dir, "relations", "v_relations_mod")
    probe_mod = load_module_from(v_dir, "rule_diversity_probe", "v_probe_mod")

    jobs = read_json(v_dir / "plan.json")
    dev_by_fam = {
        fam: [read_json(v_dir / "trajectories" / f"{j['id']}.json")
              for j in jobs if j["family"] == fam and j["split"] == "development"]
        for fam in ("increase", "remove", "undo")
    }
    workflows = []
    for job in jobs:
        if job["split"] != "holdout":
            continue
        fam = job["family"]
        dev = dev_by_fam[fam]
        row = read_json(v_dir / "trajectories" / f"{job['id']}.json")
        cand_rec = read_json(v_dir / "candidates" / f"{job['id']}.json")

        rule_pool = rel.select(rel.rule_pool(), "all", dev)
        llm_pool = rel.select(cand_rec["initial"], "all", dev)

        dev_faults = [(f"{di}:{fn}", tr, drow) for di, drow in enumerate(dev) for fn, tr in drow["faults"].items()]
        dev_probes = [(f"{di}:{pi}", tr, drow) for di, drow in enumerate(dev) for pi, tr in enumerate(probe_mod.probes(drow))]

        def rkey(r):
            return json.dumps(r, sort_keys=True, ensure_ascii=False)

        merged, seen = [], set()
        for src in (rule_pool, llm_pool):
            for r in src:
                k = rkey(r)
                if k not in seen:
                    seen.add(k)
                    merged.append(r)

        rule_keys = {rkey(r) for r in rule_pool}
        llm_idx = {rkey(r): i for i, r in enumerate(llm_pool)}
        cands = []
        for idx, r in enumerate(merged):
            k = rkey(r)
            _, _, toks = ast_stats(r)
            phases = toks & {"before", "mid", "after", "reload"}
            if "delta" in toks:
                phases.add("input")
            rhs = r["right"]
            is_const = type(rhs) in (int, bool)
            is_input = "delta" in toks
            feats = extract_structural_features(r, r["op"], is_const, is_input, phases)
            df_kills = {fk for fk, tr, drow in dev_faults if not rel.check(r, tr, drow)}
            dp_kills = {pk for pk, tr, drow in dev_probes if not rel.check(r, tr, drow)}
            feats.update(
                dev_fault_kill_rate=len(df_kills) / max(len(dev_faults), 1),
                dev_probe_kill_rate=len(dp_kills) / max(len(dev_probes), 1),
                from_rule=float(k in rule_keys),
                from_llm=float(k in llm_idx),
                llm_rank_inv=(1.0 / (1.0 + llm_idx[k])) if k in llm_idx else 0.0,
            )
            clean_ok = rel.check(r, row["clean"], row)
            benign_ok = all(rel.check(r, b, row) for b in row["benign"].values())
            h_kills = sorted(
                fn for fn, tr in row["faults"].items()
                if clean_ok and not rel.check(r, tr, row)
            )
            cands.append(dict(
                cid=f"V:{fam}:{idx}",
                repr=k,
                from_rule=(k in rule_keys),
                from_llm=(k in llm_idx),
                dev_fault_kills=sorted(df_kills),
                dev_probe_kills=sorted(dp_kills),
                dev_probe_kills_count=len(dp_kills),
                clean_ok=bool(clean_ok),
                benign_ok=bool(benign_ok),
                holdout_kills=h_kills,
                features=feats,
            ))
        workflows.append(dict(
            suite="V",
            family=f"V_{fam}",
            id=f"V_{job['id']}",
            holdout_faults=sorted(row["faults"].keys()),
            candidates=_finalize_candidates(cands),
        ))
    return workflows


def load_w():
    w_dir = VARIANTS / "W_Relation_Discovery"
    if str(w_dir) not in sys.path:
        sys.path.insert(0, str(w_dir))
    dsl = load_module_from(w_dir, "expressions_w", "w_dsl_mod")

    jobs = read_json(w_dir / "plan.json")
    dev_by_fam = {
        fam: [read_json(w_dir / "observations" / f"{j['id']}.json")
              for j in jobs if j["family"] == fam and j["split"] == "development"]
        for fam in ("sort", "detail", "handoff")
    }
    workflows = []
    for job in jobs:
        if job["split"] != "holdout":
            continue
        fam = job["family"]
        dev = dev_by_fam[fam]
        row = read_json(w_dir / "observations" / f"{job['id']}.json")
        cand_rec = read_json(w_dir / "candidate_pools" / f"{job['id']}.json")

        rule_pool = dsl.valid_pool(dsl.rule_pool(fam), dev)
        llm_pool = dsl.valid_pool(cand_rec["initial"], dev)

        dev_faults = [(f"{di}:{fn}", tr) for di, drow in enumerate(dev) for fn, tr in drow["faults"].items()]
        dev_probes = [(f"{di}:{tag}", tr) for di, tag, tr in dsl.synth(dev)]

        merged, seen = [], set()
        for src in (rule_pool, llm_pool):
            for r in src:
                k = dsl.key(r)
                if k not in seen:
                    seen.add(k)
                    merged.append(r)

        rule_keys = {dsl.key(r) for r in rule_pool}
        llm_idx = {dsl.key(r): i for i, r in enumerate(llm_pool)}
        cands = []
        for idx, r in enumerate(merged):
            k = dsl.key(r)
            _, _, toks = ast_stats(r)
            phases = toks & {"a", "b", "input"}
            rhs = r["right"]
            is_const = type(rhs) in (int, bool)
            is_input = "input" in phases
            feats = extract_structural_features(r, r["op"], is_const, is_input, phases)
            df_kills = {fk for fk, tr in dev_faults if not dsl.check(r, tr)}
            dp_kills = {pk for pk, tr in dev_probes if not dsl.check(r, tr)}
            feats.update(
                dev_fault_kill_rate=len(df_kills) / max(len(dev_faults), 1),
                dev_probe_kill_rate=len(dp_kills) / max(len(dev_probes), 1),
                from_rule=float(k in rule_keys),
                from_llm=float(k in llm_idx),
                llm_rank_inv=(1.0 / (1.0 + llm_idx[k])) if k in llm_idx else 0.0,
            )
            clean_ok = dsl.check(r, row["clean"])
            benign_ok = all(dsl.check(r, b) for b in row["benign"].values())
            h_kills = sorted(
                fn for fn, tr in row["faults"].items()
                if clean_ok and not dsl.check(r, tr)
            )
            cands.append(dict(
                cid=f"W:{fam}:{idx}",
                repr=k,
                from_rule=(k in rule_keys),
                from_llm=(k in llm_idx),
                dev_fault_kills=sorted(df_kills),
                dev_probe_kills=sorted(dp_kills),
                dev_probe_kills_count=len(dp_kills),
                clean_ok=bool(clean_ok),
                benign_ok=bool(benign_ok),
                holdout_kills=h_kills,
                features=feats,
            ))
        workflows.append(dict(
            suite="W",
            family=f"W_{fam}",
            id=f"W_{job['id']}",
            holdout_faults=sorted(row["faults"].keys()),
            candidates=_finalize_candidates(cands),
        ))
    return workflows


def load_x():
    x_dir = VARIANTS / "X_Frozen_Hybrid_Oracle"
    w_dir = VARIANTS / "W_Relation_Discovery"
    for p in (str(VARIANTS / "M_P0"), str(w_dir), str(x_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    exp_x = load_module_from(x_dir, "experiment_x", "x_exp_mod")
    dsl = exp_x.dsl

    jobs = read_json(x_dir / "plan.json")
    dev_by_fam = {
        fam: [exp_x.load(j) for j in jobs if j["family"] == fam and j["split"] == "development"]
        for fam in exp_x.FAMILIES
    }
    workflows = []
    for job in jobs:
        if job["split"] != "holdout":
            continue
        fam = job["family"]
        dev = dev_by_fam[fam]
        row = exp_x.load(job)
        cand_rec = read_json(x_dir / "candidates" / f"{job['id']}.json")

        rule_pool = dsl.valid_pool(exp_x.rule_pool(fam), dev)
        llm_pool = dsl.valid_pool(cand_rec["initial"], dev)

        dev_faults = [(f"{di}:{fn}", tr) for di, drow in enumerate(dev) for fn, tr in drow["faults"].items()]
        dev_probes = [(f"{di}:{tag}", tr) for di, tag, tr in exp_x.probes(dev)]

        merged, seen = [], set()
        for src in (rule_pool, llm_pool):
            for r in src:
                k = dsl.key(r)
                if k not in seen:
                    seen.add(k)
                    merged.append(r)

        rule_keys = {dsl.key(r) for r in rule_pool}
        llm_idx = {dsl.key(r): i for i, r in enumerate(llm_pool)}
        cands = []
        for idx, r in enumerate(merged):
            k = dsl.key(r)
            _, _, toks = ast_stats(r)
            phases = toks & {"a", "b", "input"}
            rhs = r["right"]
            is_const = type(rhs) in (int, bool)
            is_input = "input" in phases
            feats = extract_structural_features(r, r["op"], is_const, is_input, phases)
            df_kills = {fk for fk, tr in dev_faults if not dsl.check(r, tr)}
            dp_kills = {pk for pk, tr in dev_probes if not dsl.check(r, tr)}
            feats.update(
                dev_fault_kill_rate=len(df_kills) / max(len(dev_faults), 1),
                dev_probe_kill_rate=len(dp_kills) / max(len(dev_probes), 1),
                from_rule=float(k in rule_keys),
                from_llm=float(k in llm_idx),
                llm_rank_inv=(1.0 / (1.0 + llm_idx[k])) if k in llm_idx else 0.0,
            )
            clean_ok = dsl.check(r, row["clean"])
            benign_ok = all(dsl.check(r, b) for b in row["benign"].values())
            h_kills = sorted(
                fn for fn, tr in row["faults"].items()
                if clean_ok and not dsl.check(r, tr)
            )
            cands.append(dict(
                cid=f"X:{fam}:{idx}",
                repr=k,
                from_rule=(k in rule_keys),
                from_llm=(k in llm_idx),
                dev_fault_kills=sorted(df_kills),
                dev_probe_kills=sorted(dp_kills),
                dev_probe_kills_count=len(dp_kills),
                clean_ok=bool(clean_ok),
                benign_ok=bool(benign_ok),
                holdout_kills=h_kills,
                features=feats,
            ))
        workflows.append(dict(
            suite="X",
            family=f"X_{fam}",
            id=f"X_{job['id']}",
            holdout_faults=sorted(row["faults"].keys()),
            candidates=_finalize_candidates(cands),
        ))
    return workflows


def load_all():
    all_wf = load_u() + load_v() + load_w() + load_x()
    assert len(all_wf) == 72, len(all_wf)
    total_faults = sum(len(w["holdout_faults"]) for w in all_wf)
    assert total_faults == 276, total_faults
    return all_wf


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "freeze":
        mpath = HERE / "prior_sha256.json"
        if not mpath.exists():
            save_json(mpath, prior_manifest())
        print("Frozen prior_sha256.json:", len(read_json(mpath)), "files")
    elif mode == "verify":
        before = read_json(HERE / "prior_sha256.json")
        after = prior_manifest()
        bad = [k for k, v in before.items() if after.get(k) != v]
        assert not bad, f"Mismatch: {bad[:5]}"
        print(len(before), "historical files verified intact.")
    else:
        wfs = load_all()
        by_suite = {}
        for w in wfs:
            st = by_suite.setdefault(w["suite"], dict(wf=0, faults=0, full_kills=0, cands=[]))
            st["wf"] += 1
            st["faults"] += len(w["holdout_faults"])
            union_kills = set().union(*(set(c["holdout_kills"]) for c in w["candidates"]))
            st["full_kills"] += len(union_kills)
            st["cands"].append(len(w["candidates"]))
        for s, st in by_suite.items():
            print(f"Suite {s}: {st['wf']} wf, {st['faults']} faults, union_pool_kills={st['full_kills']}/{st['faults']}, avg_cands={sum(st['cands'])/len(st['cands']):.1f}")
