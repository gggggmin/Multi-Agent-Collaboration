"""Check every recorded mutant and recompute reported detection outcomes."""
from collections import Counter, defaultdict
from collect_cart import BENIGN, FAULTS, HERE, DEV_FAULTS, by_id, read, save, same_state
from relations import score


def verify():
    rows = [read(p) for p in sorted((HERE/"trajectories").glob("*.json"))]
    assert len(rows)==24
    for row in rows:
        clean = row["clean"]
        assert set(row["benign"]) == set(BENIGN)
        assert set(row["faults"]) == set(DEV_FAULTS if row["job"]["split"]=="development" else FAULTS)
        for trace in row["benign"].values():
            assert all(same_state(trace[p],clean[p]) for p in clean)
        if row["job"]["split"] == "development":
            continue
        traces = row["faults"]
        for name, trace in traces.items():
            assert not same_state(trace["reload"],clean["reload"])
            assert same_state(trace["before"],clean["before"])
            assert same_state(trace["mid"],clean["mid"]) == (name=="hold-reload-stale")
        joint = traces["hold-joint-summary"]["reload"]
        assert by_id(joint)==by_id(clean["reload"]) and joint["subtotal"]==joint["total"]
        assert joint["subtotal"]!=clean["reload"]["subtotal"]
        offset = traces["hold-count-offset"]["reload"]
        assert sum(v[0] for v in by_id(offset).values()) == sum(v[0] for v in by_id(clean["reload"]).values())
        swap = traces["hold-price-swap"]["reload"]
        assert sorted(v[1] for v in by_id(swap).values()) == sorted(v[1] for v in by_id(clean["reload"]).values())
        assert by_id(swap) != by_id(clean["reload"])
    all_results = read(HERE/"results.json")
    selections = read(HERE/"selections.json")
    summary = read(HERE/"summary.json")
    indexed = {row["job"]["id"]:row for row in rows}
    diagnostics = {}
    for budget, jobs in all_results.items():
        stats = defaultdict(Counter)
        wins = Counter()
        for key, arms in jobs.items():
            record = indexed[key]
            for method, arm in arms.items():
                obs = score(selections[budget][key][method], record)
                assert all(obs[field] == arm[field] for field in obs)
                stats[method]["killed"] += len(obs["detected"])
                stats[method]["benign"] += len(obs["benign"])
            a,g,z = (set(arms[name]["detected"]) for name in ("feedback","generic","rule"))
            wins.update(dict(feedback_exclusive=len(a-g), generic_exclusive=len(g-a),
                             rule_exclusive_vs_feedback=len(z-a), feedback_exclusive_vs_rule=len(a-z)))
        for method, totals in stats.items():
            assert all(summary["results"][budget][method][key] == value for key,value in totals.items())
        diagnostics[budget] = wins
    save(HERE/"verification.json", diagnostics)
    print("Verified 24 trajectories, all mutations and all budget scores.")
    print("Paired exclusive detections:", diagnostics)


if __name__ == "__main__":
    verify()
