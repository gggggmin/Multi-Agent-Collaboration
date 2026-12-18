"""Isolated replay of the unresolved archived cart-delete repair."""
import ast
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(HERE.parents[1] / "target_app"))
sys.path.insert(0, str(VARIANTS / "J_Business_Requirements"))
from app import app
from archive_assertions import Interpreter

from run_spree_live import launch

ORIGIN = "http://cart-fixture.test"
TARGET = "p006"
NAME = "小米14 Ultra"


def case(browser, row, spec):
    client = app.test_client()
    requests = []
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(4500)

    def transport(route):
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname != "cart-fixture.test":
            route.abort()
            return
        records = parse_qs(request.post_data or "")
        requests.append({"method": request.method, "path": parsed.path, "data": records})
        # Flask's own routing and cookie session handle setup and all form posts.
        path = "/cart/delete" if parsed.path == "/cart/line-action" and spec.get("renamed_action") else parsed.path
        response = client.open(
            path + ("?" + parsed.query if parsed.query else ""),
            method=request.method, data=request.post_data or None,
            content_type=request.headers.get("content-type"),
        )
        # Resolve same-site redirects in WSGI: fixture.test has no DNS endpoint.
        if response.location:
            response = client.get(response.location)
        route.fulfill(status=response.status_code, content_type=response.content_type,
                      body=response.get_data(as_text=True))

    context.route("**/*", transport)
    try:
        if spec["quantity"] > 1:
            with client.session_transaction() as session:
                session["cart"] = {TARGET: spec["quantity"]}
            page.goto(ORIGIN + "/cart")
        else:
            page.goto(ORIGIN + "/?keyword=" + NAME)
            page.get_by_role("button", name="加入购物车", exact=True).first.click()
            page.goto(ORIGIN + "/cart")

        card = page.locator(".card").filter(has_text=NAME).first
        assert card.is_visible()
        if spec["icon"]:
            deletion = card.locator('form[action="/cart/delete"] button')
            deletion.evaluate("(el) => { el.textContent = '×'; el.title = '从购物车移除此商品'; }")
            deletion.evaluate("(el) => el.classList.remove('btn-danger')")
            if spec.get("renamed_action"):
                deletion.evaluate("(el) => el.form.setAttribute('action', '/cart/line-action')")
        # Replay the recorded patch's exact locator list and first-match rule.
        function = next(n for n in ast.parse(row["proposed_code"]).body if isinstance(n, ast.FunctionDef))
        interpreter = Interpreter(page, page.url)
        interpreter.values["card"] = card
        choices = {}
        for statement in function.body:
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
                name = statement.targets[0].id
                if name in {"row_candidates", "page_candidates"}:
                    choices[name] = interpreter.evaluate(statement.value)
        assert len(choices) == 2
        start = len(requests)
        clicked = None
        for index, locator in enumerate(choices["row_candidates"] + choices["page_candidates"]):
            if locator.count() > 0:
                locator.first.click()
                clicked = index
                break
        post_actions = [r for r in requests[start:] if r["method"] == "POST"]
        with client.session_transaction() as session:
            cart = session.get("cart", {})
        postcondition = Interpreter(page, page.url)
        try:
            postcondition.steps(function.body[-3:])
            archive_passed = clicked is not None
        except AssertionError:
            archive_passed = False
        removed = TARGET not in cart
        correct_operation = any(
            r["path"] in {"/cart/delete", "/cart/line-action"} and r["data"].get("product_id") == [TARGET]
            for r in post_actions
        )
        return dict(spec, archive_passed=archive_passed, clicked_index=clicked,
                    operations=post_actions, target_absent=removed,
                    independent_valid=removed and correct_operation, final_cart=cart)
    finally:
        context.close()


if __name__ == "__main__":
    source = VARIANTS / "Live_LLM_Hard_Healing" / "results_live_48.json"
    matrix = json.loads(source.read_text(encoding="utf8"))["matrix"]
    row = next(r for r in matrix if r["id"] == "F4_08_cart_delete_item")
    configurations = [
        {"name": "unmodified_delete", "quantity": 1, "icon": False},
        {"name": "icon_only_delete_quantity_one", "quantity": 1, "icon": True},
        {"name": "icon_only_delete_quantity_two", "quantity": 2, "icon": True},
        {"name": "renamed_icon_delete_quantity_one", "quantity": 1, "icon": True, "renamed_action": True},
        {"name": "renamed_icon_delete_quantity_two", "quantity": 2, "icon": True, "renamed_action": True},
    ]
    with sync_playwright() as driver:
        browser = launch(driver)
        try:
            observed = [case(browser, row, spec) for spec in configurations]
            result = {"task": row["id"], "browser": browser.version, "cases": observed}
        finally:
            browser.close()
    (HERE / "cart_delete_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result, ensure_ascii=False))
