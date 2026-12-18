"""Run the action gate against archived and new cart-control scenarios."""
from collections import Counter
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OLDER = HERE.parent
K_FOLDER = OLDER / "K_Spree_Business_Requirements"
sys.path.insert(0, str(K_FOLDER))
from verify_cart_delete import ORIGIN, TARGET, app, case as replay_archived, launch

from cart_gate import action_for, verify_removal

OTHER = "p001"

# Positive and negative outcomes are specified before invoking the gate.
SCENARIOS = (
    dict(name="one_item", before={TARGET: 1}, steps=(("remove", TARGET),), expected=True),
    dict(name="multiple_units", before={TARGET: 3}, steps=(("remove", TARGET),), expected=True),
    dict(name="icon_and_renamed_route", before={TARGET: 1}, steps=(("remove", TARGET),), alias=True, expected=True),
    dict(name="other_line_unchanged", before={TARGET: 2, OTHER: 2}, steps=(("remove", TARGET),), expected=True),
    dict(name="renamed_route_with_other_line", before={OTHER: 4, TARGET: 2}, steps=(("remove", TARGET),), alias=True, expected=True),
    dict(name="target_after_other_line", before={OTHER: 1, TARGET: 1}, steps=(("remove", TARGET),), expected=True),
    dict(name="decrement_single_unit", before={TARGET: 1}, steps=(("decrease", TARGET),), expected=False),
    dict(name="decrement_multiple_units", before={TARGET: 2}, steps=(("decrease", TARGET),), expected=False),
    dict(name="remove_other_product", before={OTHER: 1,TARGET: 1}, steps=(("remove", OTHER),), expected=False),
    dict(name="change_unrelated_quantity", before={OTHER: 1,TARGET: 1},
         steps=(("remove", TARGET),("increase",OTHER)), expected=False),
    dict(name="backend_ignores_removal", before={TARGET: 1}, steps=(("remove", TARGET),), ignore=True, expected=False),
    dict(name="backend_changes_other_line", before={OTHER: 2,TARGET: 1}, steps=(("remove", TARGET),),
         modify_other=True, expected=False),
    dict(name="stale_cart_after_removal", before={TARGET: 1}, steps=(("remove", TARGET),),
         stale_dom=True, expected=False),
    dict(name="target_absent_before_action", before={OTHER: 1}, steps=(), expected=False),
)


def visible_products(page):
    products = []
    for card in page.locator(".card:visible").all():
        field = card.locator('input[name="product_id"]').first
        if field.count():
            products.append(field.input_value())
    return products


def exercise(browser, spec):
    client = app.test_client()
    with client.session_transaction() as session:
        session["cart"] = dict(spec["before"])
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(4500)
    requests = []
    remove_route = "/cart/line-action" if spec.get("alias") else "/cart/delete"

    def transport(route):
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname != "cart-fixture.test":
            route.abort()
            return
        path = parsed.path
        if request.method == "POST":
            requests.append(dict(path=path, data=parse_qs(request.post_data or "")))
        if request.method == "POST" and path == remove_route and spec.get("ignore"):
            response = client.get("/cart")
        else:
            actual_path = "/cart/delete" if path == remove_route else path
            response = client.open(actual_path, method=request.method, data=request.post_data,
                                   content_type=request.headers.get("content-type"))
        if path == remove_route and request.method == "POST" and spec.get("modify_other"):
            with client.session_transaction() as session:
                cart = session["cart"]
                cart[OTHER] += 1
                session["cart"] = cart
        if response.location:
            response = client.get(response.location)
        route.fulfill(status=response.status_code, content_type=response.content_type,
                      body=response.get_data(as_text=True))

    context.route("**/*", transport)
    try:
        page.goto(ORIGIN+"/cart")
        assert sorted(visible_products(page)) == sorted(spec["before"])
        initial_html = page.content()
        for kind, product in spec["steps"]:
            row = page.locator(f'.card:has(input[name="product_id"][value="{product}"])')
            if kind == "remove":
                button = row.locator('form[action="/cart/delete"] button')
                if spec.get("alias"):
                    button.evaluate("""(button, route) => {
                      button.textContent = '×';
                      button.form.setAttribute('action', route);
                    }""", remove_route)
                    button = row.locator(f'form[action="{remove_route}"] button')
            else:
                button = row.locator(f'form:has(input[name="action"][value="{kind}"]) button')
            button.click()
        if spec.get("stale_dom"):
            page.set_content(initial_html)
        with client.session_transaction() as session:
            after = dict(session.get("cart", {}))
        visible = visible_products(page)
        actions = [action_for(req, {remove_route}) for req in requests]
        verdict = verify_removal(TARGET, spec["before"], actions, after, visible)
        return dict(
            name=spec["name"], before=spec["before"], after=after, visible=visible,
            actions=[vars(action) for action in actions], expected=spec["expected"],
            accepted=verdict == "passed", reason=verdict, old_visible_only=TARGET not in visible,
        )
    finally:
        context.close()


def archived_controls(browser):
    archive = json.loads((K_FOLDER/"cart_delete_verification.json").read_text(encoding="utf8"))
    source = OLDER/"Live_LLM_Hard_Healing"/"results_live_48.json"
    matrix = json.loads(source.read_text(encoding="utf8"))["matrix"]
    row = next(r for r in matrix if r["id"] == archive["task"])
    cases = []
    for record in archive["cases"]:
        spec = {k: record[k] for k in ("name","quantity","icon","renamed_action") if k in record}
        observed = replay_archived(browser, row, spec)
        expected = not spec.get("renamed_action", False)
        after = observed["final_cart"]
        before = {TARGET: spec["quantity"]}
        actions = [action_for(req, {"/cart/delete","/cart/line-action"}) for req in observed["operations"]]
        # The archive reports the target field and server cart. The extra
        # visible-line consistency check is exercised by the new controls.
        verdict = verify_removal(TARGET, before, actions, after, list(after))
        cases.append(dict(**observed, expected=expected, accepted=verdict=="passed", reason=verdict))
    return cases


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = launch(driver)
        try:
            archive = archived_controls(browser)
            controls = [exercise(browser, spec) for spec in SCENARIOS]
            version = browser.version
        finally:
            browser.close()
    result = dict(archive=archive, independent_controls=controls, browser=version)
    destination = HERE/"cart_action_results.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf8")
    print("Archived:", Counter((r["expected"],r["accepted"]) for r in archive))
    print("New:", Counter((r["expected"],r["accepted"]) for r in controls))
    print("New with visibility alone:", Counter((r["expected"],r["old_visible_only"]) for r in controls))
    assert all(r["expected"] == r["accepted"] for r in archive + controls)
