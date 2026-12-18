"""Compatibility evaluation of archived terminal amount assertions.

An archived Python patch cannot be converted safely into a field-bound patch
automatically. Evaluate just its read-only amount predicate on field-specific
fixtures. Full workflow and the earlier gate results are checked separately.
"""
import ast
from decimal import Decimal
import re

from assessment import predicate
from field_gate import MoneyContract, render_amount_page


def money_row(row):
    return row["id"].startswith(("F2_", "F3_"))


def contract_for(row):
    if not money_row(row):
        raise ValueError("outside the archived amount-gate cohort")
    match = re.search(r"¥(\d+\.\d{2})", row["contract"])
    if not match:
        raise ValueError("trusted cart/order amount missing")
    field = "cart-total" if row["id"].startswith("F2_") else "order-total"
    return MoneyContract(field, Decimal(match[1]))


def terminal_amount_predicate(row):
    tree = ast.parse(row["proposed_code"])
    last = max(
        (node for node in ast.walk(tree) if isinstance(node, ast.Assert)),
        key=lambda node: node.lineno,
    )
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    }
    return last, constants


def exercise_legacy(page, row, scenarios):
    contract = contract_for(row)
    assertion, constants = terminal_amount_predicate(row)
    results = []
    for scenario in scenarios:
        html = render_amount_page(
            contract.field, scenario["total"], scenario["line"],
            extra=scenario.get("extra", ""), layout=scenario.get("layout", "standard"),
        )
        page.set_content(html)
        text = page.locator("body").inner_text()
        # Match the original order's whitespace normalization for that predicate.
        bindings = dict(constants, body=text, order_text=text, normalized=text.replace(",", "").replace(" ", ""))
        try:
            value = predicate(assertion.test, bindings)
        except (KeyError, ValueError):
            value = None
        results.append(dict(scenario, actual=value))
    return {"assertion": ast.unparse(assertion.test), "line": assertion.lineno, "checks": results}


def gate_scenarios(contract):
    money = f"¥{contract.expected:.2f}"
    changed = f"¥{contract.expected + Decimal('.11'):.2f}"
    return [
        {"name": "original_fields", "total": money, "line": money, "expected": True},
        {"name": "unrelated_line_change", "total": money, "line": changed, "expected": True},
        {"name": "wrong_total", "total": changed, "line": money, "expected": False},
        {"name": "stale_summary_elsewhere", "total": changed, "line": money,
         "extra": f"折前合计: {money}", "expected": False},
    ]


def field_gate_for_archive(page, row):
    evaluation = exercise_legacy(page, row, gate_scenarios(contract_for(row)))
    # An unsupported fragment is unresolved and cannot contribute positive feedback.
    evaluation["passed"] = all(c["actual"] is c["expected"] for c in evaluation["checks"])
    return evaluation
