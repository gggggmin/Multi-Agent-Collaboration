"""Post-hoc evaluation of filling unused assertion slots with distinct fields."""
from capture import HERE, read, save
from compare import SEARCH
from mutation import LIMIT, evaluate, greedy, score


def main():
    results = []
    for path in sorted((SEARCH / "rows").glob("*_matrix.json")):
        key = path.stem.removesuffix("_matrix")
        matrix = read(path)
        coverages = [{tuple(row) for row in item["coverage"]} for item in matrix]
        chosen = list(greedy(coverages))
        fields = {matrix[index]["assertion"]["field"] for index in chosen}
        expanded = chosen.copy()
        for index, item in enumerate(matrix):
            field = item["assertion"]["field"]
            if len(expanded) == LIMIT:
                break
            if field not in fields:
                expanded.append(index)
                fields.add(field)
        record = read(HERE / "observations" / f"{key}.json")
        checks = [matrix[i]["assertion"] for i in expanded]
        holdout = evaluate(checks, [record], development=False)[1][0]
        results.append(dict(id=key, checks=checks, added=len(expanded)-len(chosen),
                            development_gain=score(coverages, expanded)-score(coverages, chosen),
                            **{k: v for k, v in holdout.items() if k != "id"}))
    assert len(results) == 16
    save(HERE / "A_Mutation_Feedback" / "exploratory_distinct_fields.json", results)
    print("Distinct-field variant:", sum(row["clean"] for row in results), "clean,",
          sum(len(row["detected"]) for row in results), "of",
          sum(len(row["mutants"]) for row in results), "mutants")


if __name__ == "__main__":
    main()
