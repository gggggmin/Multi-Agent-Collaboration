"""Exploratory zero-call rule induction across typed reference values."""
from collections import Counter
from collect_u import CONTRACT, HERE, check_clause, prior
from run_u import BUDGETS, REFS, evaluate, fit, lookup, positives

UNITS = {
    "floor_cents": "money", "minimum_price": "money", "first_listed_price": "money",
    "detail_price": "money", "expected_total": "money", "sum_of_rendered_lines": "money",
    "subtotal_cents": "money", "total_cents": "money", "line_amount_error": "money",
    "visible_count": "count", "reported_count": "count", "expected_items": "count",
    "item_count": "count", "expected_quantity": "quantity", "item_quantity": "quantity",
    "currency": "currency", "expected_currency": "currency",
}


def infer_relations(family, rows):
    observations = positives(rows)
    result = []
    for field, _, _ in CONTRACT[family]:
        values = [obs["obs"][field] for obs in observations]
        references = [ref for ref in REFS[family] if field != ref and UNITS.get(field) is not None and
                      UNITS[field] == UNITS.get(ref)]
        constraints = [(field, op, "@" + ref) for op in ("eq", "ge", "le") for ref in references]
        equality = (field, "eq", values[0])
        valid = [rule for rule in constraints if all(check_clause(rule, obs) for obs in observations)]
        if valid and valid[0][1] == "eq":
            result.append(valid[0])
        elif all(value == values[0] for value in values):
            result.append(equality)
        elif valid:
            result.append(valid[0])
        elif all(type(value) is int and value > 0 for value in values):
            result.append((field, "gt", 0))
    return result


def main():
    jobs = prior.read(HERE / "plan.json")
    dev = {family: [lookup(job) for job in jobs if job["split"] == "development" and job["family"] == family]
           for family in CONTRACT}
    pools = {family: infer_relations(family, rows) for family, rows in dev.items()}
    frozen = {str(b): {family: fit(pool, dev[family], b, {field: 1 for field, _, _ in CONTRACT[family]}, 0)
                       for family, pool in pools.items()} for b in BUDGETS}
    prior.save(HERE / "exploratory_typed_rules_choices.json", frozen)
    results = {}
    for b in BUDGETS:
        count = Counter()
        per_family = {family: Counter() for family in CONTRACT}
        for job in jobs:
            if job["split"] == "development":
                continue
            scores = evaluate(frozen[str(b)][job["family"]], lookup(job))
            numbers = {k:v for k,v in scores.items() if type(v) is int}
            count.update(numbers)
            per_family[job["family"]].update(numbers)
        results[str(b)] = dict(total=count, families=per_family)
    prior.save(HERE / "exploratory_typed_rules.json", results)
    print({b: dict(result["total"]) for b,result in results.items()})


if __name__ == "__main__":
    main()
