"""Independent scenarios with specified truths. Kept out of gate and policy inputs."""
from decimal import Decimal
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

from field_gate import FLASK_ANCHORS, MoneyContract, render_amount_page, verify_field


def archived_scenarios(contract):
    value = contract.expected
    correct = f"¥{value:.2f}"
    wrong = f"¥{value - Decimal('.07'):.2f}"
    unrelated = f"¥{value + Decimal('4.18'):.2f}"
    return [
        {"name": "reordered_correct_total", "total": correct, "line": unrelated,
         "extra": "当前订单", "layout": "reordered", "expected": True},
        {"name": "historical_total_decoy", "total": wrong, "line": unrelated,
         "extra": f"上一笔订单合计: {correct}", "layout": "reordered", "expected": False},
        {"name": "current_line_decoy", "total": wrong, "line": correct,
         "extra": "行小计包含优惠", "layout": "reordered", "expected": False},
        {"name": "missing_amount", "total": "待确认", "line": correct,
         "extra": "当前合计尚未生成", "layout": "reordered", "expected": False},
    ]


def structured_controls(page):
    """Unseen amounts, valid representations and deliberately wrong bindings."""
    rows = []
    for field, index in product(("cart-total", "order-total"), range(12)):
        amount = Decimal("1240.37") + Decimal("217.03") * index
        if index == 0:
            amount = Decimal("0.00")
        spec = MoneyContract(field, amount)
        alt = amount + Decimal("0.09")
        money = f"¥{amount:.2f}"
        grouped = f"￥\u00a0{amount:,.2f}"
        cases = (
            ("unique_total", money, money, "#total-amount", True),
            ("nested_amount_valid_format", grouped, f"¥{alt:.2f}", ".summary strong span", True),
            ("wrong_field_equal_value", money, money, "#line-amount", False),
            ("wrong_total_correct_line", f"¥{alt:.2f}", money, "#total-amount", False),
            ("false_match_in_text", f"{money} 或更高", money, "#total-amount", False),
            ("ambiguous_locator", money, money, "#total-amount, #line-amount", False),
            ("missing_total", "待结算", money, "#total-amount", False),
        )
        for label, total, line, selector, truth in cases:
            page.set_content(render_amount_page(
                field, total, line, extra=f"历史订单金额 {money}", layout="reordered",
            ))
            outcome = verify_field(page, spec, selector)
            if outcome in {"browser_error", "invalid_selector"}:
                raise RuntimeError(f"Invalid holdout run for {field} {index} {label}: {outcome}")
            rows.append(dict(field=field, amount=str(amount), case=label, expected=truth,
                             total=total, line=line, selector=selector, verdict=outcome,
                             actual=outcome == "passed"))
    return rows


def flask_template_controls(page):
    """Exercise trusted field binding on the project's real rendered templates."""
    from flask import render_template

    app_path = Path(__file__).resolve().parents[2] / "target_app"
    sys.path.insert(0, str(app_path))
    from app import app

    records = []
    for field, index in product(("cart-total", "order-total"), range(4)):
        expected = Decimal("1386.07") + Decimal("203.71") * index
        product_row = SimpleNamespace(name=f"独立评估商品 {index}", price=float(expected), id="heldout")
        item = SimpleNamespace(product_id="heldout", product_name=product_row.name,
                               price=product_row.price, quantity=1)
        order = SimpleNamespace(id="holdout-order", created_at="2026-12-13",
                                items=[item], total=float(expected),
                                address="本地测试地址", payment_method="测试付款", status="待支付")
        with app.test_request_context("/"):
            if field == "cart-total":
                html = render_template("cart.html", items=[item], products={"heldout": product_row},
                                       total=float(expected))
                distractor = '.card span[style*="color:#888"]'
            else:
                html = render_template("order.html", order=order)
                # The line amount is separate from the summary and has no inline color.
                distractor = f'.card div:has(> span:text-is("{product_row.name} × 1")) > span:nth-child(2)'
        contract = MoneyContract(field, expected, "flask-shop")
        total_selector = FLASK_ANCHORS[field]
        for name, selector, mutation, truth in (
            ("healthy", total_selector, "none", True),
            ("equal_amount_wrong_field", distractor, "none", False),
            ("current_total_changed", total_selector, "wrong_amount", False),
            ("current_total_removed", total_selector, "remove", False),
        ):
            page.set_content(html)
            anchor = page.locator(total_selector)
            if name == "equal_amount_wrong_field":
                assert page.locator(selector).count() == 1
                assert Decimal(page.locator(selector).inner_text().replace("¥", "").strip()) == expected
            if mutation == "wrong_amount":
                prefix = "合计: " if field == "cart-total" else ""
                anchor.evaluate("(node, text) => { node.textContent = text; }",
                                f"{prefix}¥{expected + Decimal('.13'):.2f}")
            elif mutation == "remove":
                anchor.evaluate("(node) => node.remove()")
            verdict = verify_field(page, contract, selector)
            if verdict == "browser_error":
                raise RuntimeError(f"Failed to exercise {field}/{name}")
            records.append(dict(field=field, amount=str(expected), case=name, selector=selector,
                                expected=truth, verdict=verdict, actual=verdict == "passed"))
    return records
