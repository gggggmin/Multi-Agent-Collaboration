"""Freeze operator families and evaluate typed assertions over recorded observations."""
from itertools import combinations
from math import log, sqrt
import random

PREDICATES = ("eq", "gt", "ge", "lt", "le")
SCHEMA = {
    "increase": ("target_qty", "other_qty", "target_present", "other_present", "subtotal", "total"),
    "remove": ("target_qty", "other_qty", "target_present", "other_present", "subtotal", "total"),
    "hit": ("result_count", "target_found", "target_link", "target_price", "empty_message", "unrelated_count"),
    "miss": ("result_count", "target_found", "target_link", "target_price", "empty_message", "unrelated_count"),
}
CART_REFS = (
    "prior_target_qty", "prior_other_qty", "unchanged_total",
    "incremented_target_qty", "increase_total", "remaining_other_total", "target_unit_cents",
)
LIMIT = 3


def environment(record):
    inputs = record["inputs"]
    if "target_unit_cents" in inputs:
        target_price, other_price = inputs["target_unit_cents"], inputs["other_unit_cents"]
        before = record["before"]
        return dict(prior_target_qty=before["target_qty"], prior_other_qty=before["other_qty"],
                    unchanged_total=before["total"],
                    incremented_target_qty=before["target_qty"] + 1,
                    increase_total=target_price * (before["target_qty"] + 1)
                                   + other_price * before["other_qty"],
                    remaining_other_total=other_price * before["other_qty"],
                    target_unit_cents=target_price)
    return dict(target_path=inputs["target_path"])


def mutants(record, development):
    current, before = record["after"], record["before"]
    family = record["job"]["family"]
    if family == "increase":
        mutations = (
            dict(stale_quantity={"target_qty": before["target_qty"]},
                 stale_subtotal={"subtotal": before["subtotal"]},
                 stale_total={"total": before["total"]},
                 other_row_changed={"other_qty": current["other_qty"] + 1})
            if development else
            dict(wrong_item_increment={"target_qty": 1, "other_qty": 2},
                 subtotal_uses_unit_price={"subtotal": record["inputs"]["target_unit_cents"]},
                 total_uses_wrong_multiplier={"total": current["total"] + record["inputs"]["target_unit_cents"]},
                 lost_untouched_item={"other_qty": 0, "other_present": False})
        )
    elif family == "remove":
        mutations = (
            dict(target_not_removed={"target_qty": 1, "target_present": True},
                 other_quantity_changed={"other_qty": 2},
                 stale_amounts={"subtotal": before["subtotal"], "total": before["total"]})
            if development else
            dict(removed_wrong_item={"target_qty": 1, "target_present": True,
                                     "other_qty": 0, "other_present": False},
                 all_items_removed={"other_qty": 0, "other_present": False, "subtotal": 0, "total": 0},
                 total_excludes_remaining_item={"total": 0},
                 subtotal_counts_deleted_item={"subtotal": before["subtotal"]})
        )
    elif family == "hit":
        mutations = (
            dict(no_results={"result_count": 0, "target_found": False, "empty_message": True},
                 absent_price={"target_price": False},
                 broken_product_link={"target_link": ""})
            if development else
            dict(unrelated_row_added={"result_count": current["result_count"] + 1,
                                      "unrelated_count": current["unrelated_count"] + 1},
                 wrong_link_destination={"target_link": "/us/en/products/different-product"},
                 target_replaced={"target_found": False, "target_link": "", "target_price": False},
                 invalid_price_format={"target_price": False})
        )
    else:
        mutations = (
            dict(missing_empty_state={"empty_message": False},
                 catalog_fallback={"result_count": 7, "unrelated_count": 7, "empty_message": False})
            if development else
            dict(empty_notice_with_unrelated_row={"result_count": 1, "unrelated_count": 1},
                 incorrect_exact_match={"result_count": 1, "target_found": True,
                                         "target_link": record["inputs"]["target_path"]},
                 blank_content_without_explanation={"empty_message": False})
        )
    return {name: current | changes for name, changes in mutations.items()
            if any(key in record["oracle"] and record["oracle"][key] != value
                   for key, value in changes.items())}


def normalize(response, family):
    candidates = response.get("checks", []) if isinstance(response, dict) else []
    if not isinstance(candidates, list):
        return []
    valid = []
    for item in candidates[:12]:
        if not isinstance(item, dict):
            continue
        field, comparator = item.get("field"), item.get("op")
        if field not in SCHEMA[family] or comparator not in PREDICATES:
            continue
        if "ref" in item:
            if item["ref"] not in (*CART_REFS, "target_path"):
                continue
            value = {"ref": item["ref"]}
        elif type(item.get("value")) in (str, bool, int):
            value = {"value": item["value"]}
        else:
            continue
        check = dict(field=field, op=comparator, **value)
        if check not in valid:
            valid.append(check)
    return valid


def passes(check, observation, setup):
    actual = observation[check["field"]]
    expected = setup.get(check["ref"]) if "ref" in check else check["value"]
    if type(actual) is not type(expected):
        return False
    if check["op"] == "eq":
        return actual == expected
    if type(actual) is not int:
        return False
    return {"gt": actual > expected, "ge": actual >= expected,
            "lt": actual < expected, "le": actual <= expected}[check["op"]]


def evaluate(checks, rows, development):
    kills, outcomes = set(), []
    for record in rows:
        setup = environment(record)
        clean = bool(checks) and all(passes(check, record["after"], setup) for check in checks)
        cases = mutants(record, development)
        detected = [name for name, mutant in cases.items()
                    if clean and any(not passes(check, mutant, setup) for check in checks)]
        kills.update((record["job"]["id"], name) for name in detected)
        outcomes.append(dict(id=record["job"]["id"], clean=clean, mutants=list(cases), detected=detected))
    return kills, outcomes


def candidate_matrix(candidates, dev):
    pool, coverages = [], []
    for check in candidates:
        covered, results = evaluate([check], dev, development=True)
        if all(row["clean"] for row in results):
            pool.append(check)
            coverages.append(covered)
    return pool, coverages


def greedy(coverage):
    selected, covered = [], set()
    while len(selected) < LIMIT:
        remaining = [i for i in range(len(coverage)) if i not in selected]
        if not remaining:
            break
        best = max(remaining, key=lambda i: (len(coverage[i] - covered), -i))
        if len(selected) and not (coverage[best] - covered):
            break
        selected.append(best)
        covered |= coverage[best]
    return tuple(selected)


def exact(coverage):
    return max((choice for size in range(min(len(coverage), LIMIT)+1)
                for choice in combinations(range(len(coverage)), size)),
               key=lambda choice: (score(coverage, choice), -len(choice), tuple(-x for x in choice)))


def score(coverage, choice):
    return len(set().union(*(coverage[i] for i in choice)))


def mcts(coverage, seed, iterations=256):
    rng = random.Random(seed)
    stats = {}
    best, best_key = (), (0, 0, ())
    scale = max(1, len(set().union(*coverage)))
    if not coverage:
        return best
    for _ in range(iterations):
        node, path = (), [()]
        while len(node) < LIMIT:
            choices = [node + (i,) for i in range(node[-1]+1 if node else 0, len(coverage))]
            if not choices:
                break
            fresh = [choice for choice in choices if choice not in stats]
            if fresh:
                node = rng.choice(fresh)
                path.append(node)
                break
            node = max(choices, key=lambda c: stats[c][1] / stats[c][0]
                       + sqrt(2 * log(max(1, stats[node][0])) / stats[c][0]))
            path.append(node)
        rollout = list(node)
        remaining = list(range(node[-1]+1 if node else 0, len(coverage)))
        while len(rollout) < LIMIT and remaining:
            value = rng.choice(remaining)
            rollout.append(value)
            remaining = [i for i in remaining if i > value]
        for choice in (node, tuple(rollout)):
            key = (score(coverage, choice), -len(choice), tuple(-x for x in choice))
            if key > best_key:
                best, best_key = choice, key
        reward = score(coverage, rollout) / scale
        for visited in path:
            count, total = stats.get(visited, (0, 0.0))
            stats[visited] = (count + 1, total + reward)
    return best
