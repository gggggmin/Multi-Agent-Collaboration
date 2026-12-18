"""Domain-agnostic counterfactual probing and coverage-diversity joint selection."""
from dataset import check_passes, suite_passes


def generate_generic_probes(control_obs):
    """Create domain-agnostic counterfactual perturbations solely from a clean control state.

    Zero holdout fault knowledge: only flips booleans, perturbs integers at boundary/magnitude
    offsets, and replaces strings with empty or altered paths.
    """
    probes = []
    for field, val in control_obs.items():
        if type(val) is bool:
            probes.append((f"{field}__flip", field, dict(control_obs, **{field: not val})))
        elif type(val) is int:
            seen = {val}
            for tag, cand in (
                ("minus_1", max(0, val - 1)),
                ("plus_1", val + 1),
                ("zero", 0),
                ("minus_100", max(0, val - 100)),
                ("plus_100", val + 100),
            ):
                if cand not in seen:
                    seen.add(cand)
                    probes.append((f"{field}__{tag}", field, dict(control_obs, **{field: cand})))
        elif type(val) is str:
            seen = {val}
            for tag, cand in (
                ("empty", ""),
                ("wrong_path", "/us/en/products/mutated-item"),
            ):
                if cand not in seen:
                    seen.add(cand)
                    probes.append((f"{field}__{tag}", field, dict(control_obs, **{field: cand})))
    return probes


def filter_clean(checks, dev_records):
    """Keep only candidate assertions that pass every development clean observation."""
    return [
        ck for ck in checks
        if all(check_passes(ck, rec["control"], rec["refs"]) for rec in dev_records)
    ]


def probe_coverage_matrix(valid_checks, dev_records):
    """For each valid check, compute the set of (dev_id, probe_id) it kills."""
    all_probes = []
    for rec in dev_records:
        for pid, field, mut_obs in generate_generic_probes(rec["control"]):
            all_probes.append((rec["id"], pid, field, mut_obs, rec["refs"]))
    covers = []
    for ck in valid_checks:
        killed = set()
        for dev_id, pid, _field, mut_obs, refs in all_probes:
            if not check_passes(ck, mut_obs, refs):
                killed.add((dev_id, pid))
        covers.append(killed)
    return all_probes, covers


def summarize_surviving_probes(current_checks, dev_records):
    """Return structured, leak-free diagnostic summary of generic probes surviving current_checks."""
    clean_checks = filter_clean(current_checks, dev_records)
    checked_fields = {ck["field"] for ck in clean_checks}
    field_stats = {}
    for rec in dev_records:
        for pid, field, mut_obs in generate_generic_probes(rec["control"]):
            entry = field_stats.setdefault(field, {"total": 0, "survived": 0, "examples": []})
            entry["total"] += 1
            if suite_passes(clean_checks, mut_obs, rec["refs"]) if clean_checks else True:
                entry["survived"] += 1
                if len(entry["examples"]) < 2:
                    entry["examples"].append(f"{rec['control'][field]!r} -> {mut_obs[field]!r}")
    uncovered_fields = []
    weak_fields = []
    for field, st in field_stats.items():
        if st["survived"] == 0:
            continue
        item = dict(
            field=field,
            survived_probes=st["survived"],
            total_probes=st["total"],
            example_perturbations=st["examples"],
        )
        if field not in checked_fields:
            uncovered_fields.append(item)
        else:
            weak_fields.append(item)
    return dict(
        uncovered_fields=uncovered_fields,
        weak_comparator_fields=weak_fields,
    )


def select_joint(pool, dev_records, budget, diversity_weight=100.0):
    """Joint Coverage + Field-Diversity selector under assertion budget.

    Fixes Q/R's greedy early-stopping bug:
    - Each step scores candidate i by:
      (new_field_bonus * diversity_weight + new_probe_kills, total_probe_kills, -i)
    - Prioritizes covering distinct business fields that kill surviving generic probes,
      while preferring tighter comparators (e.g., eq over gt/ge) that kill more boundary probes.
    """
    valid = filter_clean(pool, dev_records)
    if not valid:
        return []
    _all_probes, covers = probe_coverage_matrix(valid, dev_records)
    chosen_idx = []
    killed = set()
    covered_fields = set()
    cap = min(budget, len(valid))
    while len(chosen_idx) < cap:
        best = max(
            (i for i in range(len(valid)) if i not in chosen_idx),
            key=lambda i: (
                len(covers[i] - killed) > 0,  # must add real discriminatory power if possible
                (1.0 if valid[i]["field"] not in covered_fields else 0.0) * diversity_weight
                + len(covers[i] - killed),
                len(covers[i]),
                -i,
            ),
        )
        chosen_idx.append(best)
        killed |= covers[best]
        covered_fields.add(valid[best]["field"])
    return [valid[i] for i in chosen_idx]
