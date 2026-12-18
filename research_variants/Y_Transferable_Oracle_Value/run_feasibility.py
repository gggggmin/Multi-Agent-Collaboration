"""Gate 1 (Exhaustive Headroom) & Gate 2 (Leave-One-Family-Out / Leave-One-Suite-Out TOVL) Feasibility Check.

100% offline, zero API calls, zero holdout leakage, fixed a-priori hyperparameters.
"""
from collections import defaultdict
from itertools import combinations
from statistics import mean
import random
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from load_uvwx import HERE, load_all, save_json

BUDGETS = (1, 2, 3, 4, 5)
FEATURE_NAMES = None  # populated deterministically from sorted feature keys


def eval_subset(chosen, wf):
    """Return (clean_ok, benign_ok, n_killed, total_faults)."""
    if not chosen:
        return False, False, 0, len(wf["holdout_faults"])
    clean_ok = all(c["clean_ok"] for c in chosen)
    benign_ok = all(c["benign_ok"] for c in chosen)
    if not clean_ok:
        return False, benign_ok, 0, len(wf["holdout_faults"])
    killed = set().union(*(set(c["holdout_kills"]) for c in chosen))
    return True, benign_ok, len(killed), len(wf["holdout_faults"])


def exhaustive_best(cands, wf, budget):
    """Exact optimal subset of size <= budget maximizing holdout fault kills (clean & benign safe)."""
    safe = [c for c in cands if c["clean_ok"] and c["benign_ok"]]
    # Deduplicate by exact holdout_kills frozenset (exact equivalence for maximization)
    unique_by_kills = {}
    for c in safe:
        ks = frozenset(c["holdout_kills"])
        if ks and ks not in unique_by_kills:
            unique_by_kills[ks] = c
    items = list(unique_by_kills.items())
    if not items:
        return 0
    cap = min(budget, len(items))
    # Fast exact check: if union of all items <= cap, return union size
    full_union = set().union(*(ks for ks, _ in items))
    if len(items) <= cap:
        return len(full_union)
    best = 0
    for comb in combinations(items, cap):
        u = len(set().union(*(ks for ks, _ in comb)))
        if u > best:
            best = u
            if best == len(full_union):
                break
    return best


def select_dev_probe(cands, budget):
    """Strongest baseline from U/V/W/X: greedy dev_fault_kills -> dev_probe_kills -> order."""
    cap = min(budget, len(cands))
    chosen_idx, covered_f, covered_p = [], set(), set()
    df_sets = [set(c["dev_fault_kills"]) for c in cands]
    dp_sets = [set(c["dev_probe_kills"]) for c in cands]
    while len(chosen_idx) < cap:
        best = max(
            (i for i in range(len(cands)) if i not in chosen_idx),
            key=lambda i: (len(df_sets[i] - covered_f), len(dp_sets[i] - covered_p), -i),
        )
        chosen_idx.append(best)
        covered_f |= df_sets[best]
        covered_p |= dp_sets[best]
    return [cands[i] for i in chosen_idx]


def select_tovl(cands, scores, budget, gamma=0.25):
    """Redundancy-discounted submodular selection using learned transferable oracle values."""
    cap = min(budget, len(cands))
    chosen_idx, covered_p = [], set()
    dp_sets = [set(c["dev_probe_kills"]) for c in cands]
    while len(chosen_idx) < cap:
        def gain(i):
            p = dp_sets[i]
            novelty = (len(p - covered_p) / len(p)) if p else 1.0
            return (scores[i] * (gamma + (1.0 - gamma) * novelty), scores[i], -i)

        best = max((i for i in range(len(cands)) if i not in chosen_idx), key=gain)
        chosen_idx.append(best)
        covered_p |= dp_sets[best]
    return [cands[i] for i in chosen_idx]


def feat_matrix(wfs, fnames):
    X, y_bin, y_rate = [], [], []
    for wf in wfs:
        n_faults = max(len(wf["holdout_faults"]), 1)
        for c in wf["candidates"]:
            X.append([c["features"][k] for k in fnames])
            y_bin.append(1 if len(c["holdout_kills"]) > 0 else 0)
            y_rate.append(len(c["holdout_kills"]) / n_faults)
    return np.asarray(X, dtype=float), np.asarray(y_bin, dtype=int), np.asarray(y_rate, dtype=float)


def bootstrap_ci(diffs, n_boot=5000, seed=20261217):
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


def summarize_method(wf_results):
    """wf_results: list of dict(suite, family, id, total, by_b={1..5: killed})."""
    total_faults = sum(r["total"] for r in wf_results)
    by_b = {}
    by_suite = defaultdict(lambda: {b: [0, 0] for b in BUDGETS})
    by_family = defaultdict(lambda: {b: [0, 0] for b in BUDGETS})
    for b in BUDGETS:
        k = sum(r["by_b"][b] for r in wf_results)
        by_b[str(b)] = dict(killed=k, total=total_faults, rate_pct=round(k / total_faults * 100, 2))
        for r in wf_results:
            by_suite[r["suite"]][b][0] += r["by_b"][b]
            by_suite[r["suite"]][b][1] += r["total"]
            by_family[r["family"]][b][0] += r["by_b"][b]
            by_family[r["family"]][b][1] += r["total"]
    auc = round(mean(by_b[str(b)]["rate_pct"] for b in BUDGETS), 2)
    suite_fmt = {
        s: {str(b): f"{v[0]}/{v[1]}" for b, v in bd.items()}
        | dict(auc=round(mean(v[0] / v[1] * 100 for v in bd.values()), 2))
        for s, bd in sorted(by_suite.items())
    }
    fam_fmt = {
        f: {str(b): f"{v[0]}/{v[1]}" for b, v in bd.items()}
        | dict(auc=round(mean(v[0] / v[1] * 100 for v in bd.values()), 2))
        for f, bd in sorted(by_family.items())
    }
    return dict(by_budget=by_b, auc_pct=auc, by_suite=suite_fmt, by_family=fam_fmt)


def main():
    wfs = load_all()
    fnames = sorted(wfs[0]["candidates"][0]["features"].keys())
    families = sorted({w["family"] for w in wfs})
    suites = sorted({w["suite"] for w in wfs})

    # Precompute baselines & Gate 1 exhaustive upper bound
    results = {
        m: [] for m in (
            "random", "rule_probe", "hybrid_probe",
            "tovl_lr_lofo", "tovl_ridge_lofo", "tovl_ridge_lofo_topB",
            "tovl_lr_loso", "tovl_ridge_loso",
            "exhaustive_rule_only", "exhaustive_hybrid",
        )
    }

    # Gate 1: Baselines + Exhaustive Oracle
    rng = random.Random(20261217)
    for wf in wfs:
        cands = wf["candidates"]
        rule_cands = [c for c in cands if c["from_rule"]]
        n_faults = len(wf["holdout_faults"])
        base_meta = dict(suite=wf["suite"], family=wf["family"], id=wf["id"], total=n_faults)

        # Random (100 draws)
        rand_b = {}
        for b in BUDGETS:
            cap = min(b, len(cands))
            rand_b[b] = mean(eval_subset(rng.sample(cands, cap), wf)[2] for _ in range(100))
        results["random"].append(base_meta | dict(by_b=rand_b))

        # Rule + dev probe
        rp_b = {b: eval_subset(select_dev_probe(rule_cands, b), wf)[2] for b in BUDGETS}
        results["rule_probe"].append(base_meta | dict(by_b=rp_b))

        # Hybrid + dev probe
        hp_b = {b: eval_subset(select_dev_probe(cands, b), wf)[2] for b in BUDGETS}
        results["hybrid_probe"].append(base_meta | dict(by_b=hp_b))

        # Exhaustive optimal (rule-only and merged hybrid)
        er_b = {b: exhaustive_best(rule_cands, wf, b) for b in BUDGETS}
        eh_b = {b: exhaustive_best(cands, wf, b) for b in BUDGETS}
        results["exhaustive_rule_only"].append(base_meta | dict(by_b=er_b))
        results["exhaustive_hybrid"].append(base_meta | dict(by_b=eh_b))

    # Gate 2A: Leave-One-Family-Out CV (12 folds)
    lofo_coefs = []
    for test_fam in families:
        train_wfs = [w for w in wfs if w["family"] != test_fam]
        test_wfs = [w for w in wfs if w["family"] == test_fam]
        X_tr, y_bin, y_rate = feat_matrix(train_wfs, fnames)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
        lr.fit(X_tr, y_bin)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_tr, y_rate)
        lofo_coefs.append(ridge.named_steps["ridge"].coef_.tolist())

        for wf in test_wfs:
            cands = wf["candidates"]
            X_te = np.asarray([[c["features"][k] for k in fnames] for c in cands], dtype=float)
            p_lr = lr.predict_proba(X_te)[:, 1]
            v_rg = np.clip(ridge.predict(X_te), 0.0, None)
            meta = dict(suite=wf["suite"], family=wf["family"], id=wf["id"], total=len(wf["holdout_faults"]))

            results["tovl_lr_lofo"].append(meta | dict(by_b={
                b: eval_subset(select_tovl(cands, p_lr, b, gamma=0.25), wf)[2] for b in BUDGETS
            }))
            results["tovl_ridge_lofo"].append(meta | dict(by_b={
                b: eval_subset(select_tovl(cands, v_rg, b, gamma=0.25), wf)[2] for b in BUDGETS
            }))
            results["tovl_ridge_lofo_topB"].append(meta | dict(by_b={
                b: eval_subset(select_tovl(cands, v_rg, b, gamma=1.0), wf)[2] for b in BUDGETS
            }))

    # Gate 2B: Leave-One-Suite-Out CV (4 folds — strictest cross-domain test!)
    for test_suite in suites:
        train_wfs = [w for w in wfs if w["suite"] != test_suite]
        test_wfs = [w for w in wfs if w["suite"] == test_suite]
        X_tr, y_bin, y_rate = feat_matrix(train_wfs, fnames)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
        lr.fit(X_tr, y_bin)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_tr, y_rate)

        for wf in test_wfs:
            cands = wf["candidates"]
            X_te = np.asarray([[c["features"][k] for k in fnames] for c in cands], dtype=float)
            p_lr = lr.predict_proba(X_te)[:, 1]
            v_rg = np.clip(ridge.predict(X_te), 0.0, None)
            meta = dict(suite=wf["suite"], family=wf["family"], id=wf["id"], total=len(wf["holdout_faults"]))

            results["tovl_lr_loso"].append(meta | dict(by_b={
                b: eval_subset(select_tovl(cands, p_lr, b, gamma=0.25), wf)[2] for b in BUDGETS
            }))
            results["tovl_ridge_loso"].append(meta | dict(by_b={
                b: eval_subset(select_tovl(cands, v_rg, b, gamma=0.25), wf)[2] for b in BUDGETS
            }))

    # Reorder LOFO/LOSO rows to match wfs order by id
    id_order = [w["id"] for w in wfs]
    for m in results:
        by_id = {r["id"]: r for r in results[m]}
        results[m] = [by_id[i] for i in id_order]

    summary = {m: summarize_method(rows) for m, rows in results.items()}

    # Paired bootstrap CIs (workflow-level n=72 AND family-level n=12) for B=3 and AUC
    def paired_eval(m_new, m_ref):
        out = {}
        for metric in ("B3", "AUC"):
            wf_diffs = []
            fam_bucket = defaultdict(list)
            for rn, rr in zip(results[m_new], results[m_ref], strict=True):
                if metric == "B3":
                    dn = rn["by_b"][3] / rn["total"]
                    dr = rr["by_b"][3] / rr["total"]
                else:
                    dn = mean(rn["by_b"][b] / rn["total"] for b in BUDGETS)
                    dr = mean(rr["by_b"][b] / rr["total"] for b in BUDGETS)
                wf_diffs.append(dn - dr)
                fam_bucket[rn["family"]].append(dn - dr)
            fam_diffs = [mean(v) for v in fam_bucket.values()]
            out[metric] = dict(
                workflow_ci=bootstrap_ci(wf_diffs),
                family_ci=bootstrap_ci(fam_diffs),
            )
        return out

    comparisons = {}
    for m_new in ("tovl_lr_lofo", "tovl_ridge_lofo", "tovl_lr_loso", "tovl_ridge_loso"):
        for m_ref in ("rule_probe", "hybrid_probe"):
            comparisons[f"{m_new}_vs_{m_ref}"] = paired_eval(m_new, m_ref)

    # Top learned feature weights (average Ridge coef across 12 LOFO folds)
    mean_coefs = np.mean(np.asarray(lofo_coefs), axis=0)
    top_features = sorted(
        [(fnames[i], round(float(mean_coefs[i]), 4)) for i in range(len(fnames))],
        key=lambda x: -abs(x[1]),
    )

    report_data = dict(
        n_workflows=len(wfs),
        n_families=len(families),
        total_faults=276,
        features=fnames,
        top_ridge_features=top_features,
        methods=summary,
        comparisons=comparisons,
    )
    save_json(HERE / "feasibility_summary.json", report_data)

    print("=== GATE 1 & GATE 2 SUMMARY (12 families, 72 workflows, 276 faults) ===")
    print(f"{'Method':24s} | {'B=1':>7s} | {'B=2':>7s} | {'B=3':>12s} | {'B=4':>7s} | {'B=5':>7s} | {'AUC':>6s}")
    for m in (
        "random", "rule_probe", "hybrid_probe",
        "tovl_lr_lofo", "tovl_ridge_lofo", "tovl_ridge_lofo_topB",
        "tovl_lr_loso", "tovl_ridge_loso",
        "exhaustive_rule_only", "exhaustive_hybrid",
    ):
        s = summary[m]
        b = s["by_budget"]
        print(
            f"{m:24s} | {b['1']['rate_pct']:6.2f}% | {b['2']['rate_pct']:6.2f}% | "
            f"{b['3']['killed']:3.0f} ({b['3']['rate_pct']:5.2f}%) | "
            f"{b['4']['rate_pct']:6.2f}% | {b['5']['rate_pct']:6.2f}% | {s['auc_pct']:5.2f}%"
        )

    print("\n=== Per-Suite B=3 (killed/total) & AUC ===")
    for sname in suites:
        parts = []
        for m in ("rule_probe", "hybrid_probe", "tovl_ridge_lofo", "tovl_ridge_loso", "exhaustive_hybrid"):
            st = summary[m]["by_suite"][sname]
            parts.append(f"{m}={st['3']}({st['auc']:.1f}%)")
        print(f"  Suite {sname}: " + " | ".join(parts))

    print("\n=== Paired Bootstrap 95% CIs (pp) ===")
    for k, v in comparisons.items():
        b3w = v["B3"]["workflow_ci"]
        b3f = v["B3"]["family_ci"]
        aucw = v["AUC"]["workflow_ci"]
        aucf = v["AUC"]["family_ci"]
        print(f"  {k:34s} | B3(wf)={b3w['mean_pp']:+6.2f} [{b3w['ci95_low_pp']:+6.2f},{b3w['ci95_high_pp']:+6.2f}] "
              f"B3(fam)={b3f['mean_pp']:+6.2f} [{b3f['ci95_low_pp']:+6.2f},{b3f['ci95_high_pp']:+6.2f}] | "
              f"AUC(wf)={aucw['mean_pp']:+6.2f} [{aucw['ci95_low_pp']:+6.2f},{aucw['ci95_high_pp']:+6.2f}] "
              f"AUC(fam)={aucf['mean_pp']:+6.2f} [{aucf['ci95_low_pp']:+6.2f},{aucf['ci95_high_pp']:+6.2f}]")

    print("\n=== Top Learned Ridge Feature Weights (LOFO mean) ===")
    for fn, w in top_features[:10]:
        print(f"  {fn:24s}: {w:+.4f}")


if __name__ == "__main__":
    main()
