"""Upgraded CG-COS: Contract-Weighted Submodular Selection + Risk-Aware Adaptive Early Stopping.

Runs 100% offline on the 40 frozen holdout workflows (162 frozen faults) and 280 archived
DeepSeek responses in T_Contract_Counterfactual_Synthesis (zero extra API calls, zero leakage).
"""
from collections import defaultdict
from math import log
from statistics import mean
import random
import sys

from sklearn.feature_extraction.text import TfidfVectorizer

from dataset import (
    FAMILIES, FIELDS_DESC, HERE, evaluate_record, load_corpus,
    load_records, read_json, save_json,
)
from probes import filter_clean, generate_generic_probes, probe_coverage_matrix

BUDGETS = (3, 4, 5)
TAUS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 1.0)


def contract_field_weights(family, contract_bodies, beta=2.0):
    """Compute contract-aligned risk weights w_f = 1 + beta * cos_sim(field_desc, contract_text)."""
    fields = list(FIELDS_DESC[family].keys())
    if beta <= 0 or not contract_bodies:
        return {f: 1.0 for f in fields}
    contract_text = "\n".join(contract_bodies)
    texts = [contract_text] + [f"{f} {FIELDS_DESC[family][f]}" for f in fields]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    mat = vec.fit_transform(texts)
    sims = (mat[1:] @ mat[0].T).toarray().ravel()
    return {f: float(1.0 + beta * max(0.0, sim)) for f, sim in zip(fields, sims, strict=True)}


def residual_risk(initial_pool, dev_records, field_weights):
    """Compute weighted residual counterfactual probe survival rate R(S_0) in [0, 1]."""
    valid = filter_clean(initial_pool, dev_records)
    all_probes, covers = probe_coverage_matrix(valid, dev_records)
    killed = set().union(*covers) if covers else set()
    total_w = 0.0
    survived_w = 0.0
    for dev_id, pid, field, _mut_obs, _refs in all_probes:
        w = field_weights.get(field, 1.0)
        total_w += w
        if (dev_id, pid) not in killed:
            survived_w += w
    return (survived_w / total_w) if total_w > 0 else 0.0


def select_submodular(pool, dev_records, budget, field_weights, lam=25.0):
    """Budgeted Monotone Submodular Maximization with Concave Field Diversity.

    Objective:
      F(S) = sum_{m in Kill(S)} w_m + lam * sum_{f} w_f * log(1 + |S_f|)

    Since Kill(S) is a weighted coverage function and log(1 + |S_f|) is concave non-decreasing,
    F(S) is normalized, monotone, and submodular, giving a (1 - 1/e) greedy approximation guarantee.
    """
    valid = filter_clean(pool, dev_records)
    if not valid:
        return []
    all_probes, covers = probe_coverage_matrix(valid, dev_records)
    probe_w = {(dev_id, pid): field_weights.get(field, 1.0)
               for dev_id, pid, field, _mut_obs, _refs in all_probes}

    chosen_idx = []
    killed = set()
    field_counts = defaultdict(int)
    cap = min(budget, len(valid))
    while len(chosen_idx) < cap:
        def marginal_gain(i):
            ck = valid[i]
            f = ck["field"]
            new_probes = covers[i] - killed
            cov_gain = sum(probe_w[p] for p in new_probes)
            div_gain = lam * field_weights.get(f, 1.0) * (log(1 + field_counts[f] + 1) - log(1 + field_counts[f]))
            # Tie-break by total probe weight then original model rank
            return (len(new_probes) > 0, round(cov_gain + div_gain, 9), sum(probe_w[p] for p in covers[i]), -i)

        best = max((i for i in range(len(valid)) if i not in chosen_idx), key=marginal_gain)
        chosen_idx.append(best)
        killed |= covers[best]
        field_counts[valid[best]["field"]] += 1
    return [valid[i] for i in chosen_idx]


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


def evaluate_variant(rows, records_by_id, dev_by_family, corpus_by_name, base_arm, refined_arm, tau, beta, lam):
    """Evaluate adaptive early-stopping + submodular selection across B=3,4,5."""
    out_by_budget = {}
    early_stopped = 0
    risks = []
    total_calls = 0
    total_tokens = 0
    per_wf_rates = {str(b): [] for b in BUDGETS}
    per_budget_totals = {str(b): dict(clean=0, killed=0, total=0) for b in BUDGETS}
    per_budget_fam = {str(b): defaultdict(lambda: dict(clean=0, killed=0, total=0)) for b in BUDGETS}

    for r in rows:
        fam = r["family"]
        dev = dev_by_family[fam]
        rec = records_by_id[r["id"]]
        contract_bodies = [corpus_by_name[name] for name in r["rerank_top2"] if name in corpus_by_name]
        fw = contract_field_weights(fam, contract_bodies, beta=beta)

        init_pool = r["arms"][base_arm]["pool"]
        risk = residual_risk(init_pool, dev, fw)
        risks.append(risk)

        if risk <= tau:
            early_stopped += 1
            pool = init_pool
            calls = r["arms"][base_arm]["calls"]
        else:
            pool = r["arms"][refined_arm]["pool"]
            calls = r["arms"][refined_arm]["calls"]

        total_calls += len(calls)
        total_tokens += sum(c["tokens"] for c in calls)

        for b in BUDGETS:
            bkey = str(b)
            chosen = select_submodular(pool, dev, b, fw, lam=lam)
            ev = evaluate_record(chosen, rec)
            per_budget_totals[bkey]["clean"] += int(ev["clean"])
            per_budget_totals[bkey]["killed"] += len(ev["detected"])
            per_budget_totals[bkey]["total"] += ev["total"]
            per_wf_rates[bkey].append(len(ev["detected"]) / ev["total"])
            f = per_budget_fam[bkey][fam]
            f["clean"] += int(ev["clean"])
            f["killed"] += len(ev["detected"])
            f["total"] += ev["total"]

    for b in BUDGETS:
        bkey = str(b)
        tot = per_budget_totals[bkey]
        out_by_budget[bkey] = dict(
            clean=tot["clean"],
            killed=tot["killed"],
            total=tot["total"],
            detection_rate_pct=round(tot["killed"] / tot["total"] * 100, 2),
            by_family=dict(per_budget_fam[bkey]),
        )

    return dict(
        tau=tau,
        beta=beta,
        lam=lam,
        early_stopped=early_stopped,
        early_stop_pct=round(early_stopped / len(rows) * 100, 1),
        mean_initial_risk=round(mean(risks), 4),
        logical_calls=total_calls,
        logical_tokens=total_tokens,
        by_budget=out_by_budget,
        wf_rates=per_wf_rates,
    )


def main():
    by_family = load_records()
    records_by_id = {
        rec["id"]: rec
        for fam in FAMILIES
        for rec in by_family[fam]["holdout"]
    }
    dev_by_family = {fam: by_family[fam]["dev"] for fam in FAMILIES}
    corpus_by_name = {d["name"]: d["body"] for d in load_corpus()}
    rows = [read_json(p) for p in sorted((HERE / "rows").glob("*.json"))]
    assert len(rows) == 40

    # Baseline workflow rates from summary rows
    base_rates = {arm: {str(b): [] for b in BUDGETS} for arm in ("single", "lexical_rag", "rerank_c", "generic_rev")}
    for r in rows:
        for arm in base_rates:
            for b in BUDGETS:
                res = r["arms"][arm]["by_budget"][str(b)]
                base_rates[arm][str(b)].append(len(res["detected"]) / res["total"])

    # 1. Pareto frontier sweep for Adaptive CG-COS (rerank_c -> cg_cos, beta=2.0) and Adaptive CF-A (single -> counterfactual_a, beta=0.0)
    pareto_cg_cos = []
    pareto_cf_a = []
    for tau in TAUS:
        res_cg = evaluate_variant(rows, records_by_id, dev_by_family, corpus_by_name,
                                  "rerank_c", "cg_cos", tau=tau, beta=2.0, lam=25.0)
        res_cf = evaluate_variant(rows, records_by_id, dev_by_family, corpus_by_name,
                                  "single", "counterfactual_a", tau=tau, beta=0.0, lam=25.0)
        pareto_cg_cos.append({k: v for k, v in res_cg.items() if k != "wf_rates"})
        pareto_cf_a.append({k: v for k, v in res_cf.items() if k != "wf_rates"})

    # 2. Submodular ablation at tau=0.0 (always refine) and recommended operating point tau=0.20
    ablation_configs = [
        ("cg_cos_submod_tau0", "rerank_c", "cg_cos", 0.0, 2.0, 25.0),
        ("cg_cos_submod_tau020", "rerank_c", "cg_cos", 0.20, 2.0, 25.0),
        ("cg_cos_no_contract_w", "rerank_c", "cg_cos", 0.0, 0.0, 25.0),
        ("cg_cos_no_diversity", "rerank_c", "cg_cos", 0.0, 2.0, 0.0),
        ("cf_a_submod_tau0", "single", "counterfactual_a", 0.0, 0.0, 25.0),
        ("cf_a_submod_tau020", "single", "counterfactual_a", 0.20, 0.0, 25.0),
    ]
    ablations = {}
    for name, b_arm, r_arm, tau, beta, lam in ablation_configs:
        res = evaluate_variant(rows, records_by_id, dev_by_family, corpus_by_name,
                               b_arm, r_arm, tau=tau, beta=beta, lam=lam)
        cis = {}
        for b in BUDGETS:
            bkey = str(b)
            cis[bkey] = {
                f"vs_{ref}": bootstrap_ci([o - ref_v for o, ref_v in zip(res["wf_rates"][bkey], base_rates[ref][bkey], strict=True)])
                for ref in ("single", "rerank_c", "generic_rev")
            }
        ablations[name] = {k: v for k, v in res.items() if k != "wf_rates"} | dict(paired_cis=cis)

    out = dict(
        pareto_cg_cos=pareto_cg_cos,
        pareto_cf_a=pareto_cf_a,
        ablations=ablations,
    )
    save_json(HERE / "submodular_adaptive_summary.json", out)

    print("=== Pareto Frontier: Adaptive CG-COS (beta=2.0, lam=25.0) ===")
    print(f"{'tau':>5s} | {'Stop%':>5s} | {'Calls':>5s} | {'Tokens':>6s} | {'B=3':>12s} | {'B=4':>12s} | {'B=5':>12s}")
    for row in pareto_cg_cos:
        b3 = row["by_budget"]["3"]
        b4 = row["by_budget"]["4"]
        b5 = row["by_budget"]["5"]
        print(f"{row['tau']:5.2f} | {row['early_stop_pct']:5.1f} | {row['logical_calls']:5d} | {row['logical_tokens']:6d} | "
              f"{b3['killed']:3d} ({b3['detection_rate_pct']:5.2f}%) | "
              f"{b4['killed']:3d} ({b4['detection_rate_pct']:5.2f}%) | "
              f"{b5['killed']:3d} ({b5['detection_rate_pct']:5.2f}%)")

    print("\n=== Pareto Frontier: Adaptive Counterfactual-A (beta=0.0, lam=25.0) ===")
    print(f"{'tau':>5s} | {'Stop%':>5s} | {'Calls':>5s} | {'Tokens':>6s} | {'B=3':>12s} | {'B=4':>12s} | {'B=5':>12s}")
    for row in pareto_cf_a:
        b3 = row["by_budget"]["3"]
        b4 = row["by_budget"]["4"]
        b5 = row["by_budget"]["5"]
        print(f"{row['tau']:5.2f} | {row['early_stop_pct']:5.1f} | {row['logical_calls']:5d} | {row['logical_tokens']:6d} | "
              f"{b3['killed']:3d} ({b3['detection_rate_pct']:5.2f}%) | "
              f"{b4['killed']:3d} ({b4['detection_rate_pct']:5.2f}%) | "
              f"{b5['killed']:3d} ({b5['detection_rate_pct']:5.2f}%)")

    print("\n=== Key Ablations (B=3 / B=4 / B=5) ===")
    for name, ab in ablations.items():
        b3, b4, b5 = ab["by_budget"]["3"], ab["by_budget"]["4"], ab["by_budget"]["5"]
        ci5_s = ab["paired_cis"]["5"]["vs_single"]
        ci5_g = ab["paired_cis"]["5"]["vs_generic_rev"]
        print(f"  {name:22s}: calls={ab['logical_calls']:3d} tok={ab['logical_tokens']:5d} | "
              f"B3={b3['killed']:3d}({b3['detection_rate_pct']:5.2f}%) "
              f"B4={b4['killed']:3d}({b4['detection_rate_pct']:5.2f}%) "
              f"B5={b5['killed']:3d}({b5['detection_rate_pct']:5.2f}%) | "
              f"vs_single={ci5_s['mean_pp']:+5.2f}pp vs_gen={ci5_g['mean_pp']:+5.2f}pp")


if __name__ == "__main__":
    main()
