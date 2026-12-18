"""Non-LLM strong baseline: infer snapshot/reference invariants from the 2 dev clean observations.

For each field: if some reference equals the field on every dev control -> eq ref;
elif the value is identical across dev controls -> eq value. No model calls.
Selection uses the same submodular selector (beta=0) for fairness.
"""
from dataset import FAMILIES, FIELDS_DESC, HERE, evaluate_record, load_records, save_json
from submodular_adaptive import select_submodular

BUDGETS = (3, 4, 5, 6)


def infer(family, dev):
    checks = []
    for f in FIELDS_DESC[family]:
        refs = [r for r in dev[0]["refs"]
                if all(f in d["control"] and d["refs"].get(r) == d["control"][f]
                       and type(d["refs"][r]) is type(d["control"][f]) for d in dev)]
        if refs:
            checks.append(dict(field=f, op="eq", ref=refs[0]))
        elif all(f in d["control"] for d in dev) and len({repr(d["control"][f]) for d in dev}) == 1:
            checks.append(dict(field=f, op="eq", value=dev[0]["control"][f]))
    return checks


def main():
    by = load_records()
    out = {}
    for b in BUDGETS:
        clean = killed = total = 0
        fam_stats = {}
        for fam in FAMILIES:
            dev = by[fam]["dev"]
            pool = infer(fam, dev)
            fk = ft = fc = 0
            for rec in by[fam]["holdout"]:
                chosen = select_submodular(pool, dev, b, {f: 1.0 for f in FIELDS_DESC[fam]})
                ev = evaluate_record(chosen, rec)
                fc += ev["clean"]; fk += len(ev["detected"]); ft += ev["total"]
            fam_stats[fam] = dict(pool=pool, clean=fc, killed=fk, total=ft)
            clean += fc; killed += fk; total += ft
        out[str(b)] = dict(clean=clean, killed=killed, total=total,
                           rate=round(killed / total * 100, 2), by_family=fam_stats)
        print(f"B={b}: clean={clean}/40 killed={killed}/{total} ({killed/total*100:.2f}%)")
    for fam, st in out["5"]["by_family"].items():
        print(f"  {fam:17s} {st['killed']:2d}/{st['total']:2d} clean={st['clean']} pool={[c['field'] for c in st['pool']]}")
    save_json(HERE / "rule_baseline_summary.json", out)


if __name__ == "__main__":
    main()
