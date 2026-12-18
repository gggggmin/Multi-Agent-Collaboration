"""Run trusted field mapping against the unmodified local Flask templates."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from flask import render_template
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "I_Business_Field_Gate"))
sys.path.insert(0, str(HERE.parents[1] / "target_app"))
from app import app
from business_gate import Requirement, observe_requirements


def map_flask_fields(page):
    """Add trusted observation markers to the local response snapshot only."""
    page.locator(".container").evaluate("""root => {
        root.setAttribute('data-business-root', '');
        for (const card of root.querySelectorAll('.card')) {
          if (!card.querySelector(':scope > h3') ||
              !card.querySelector('input[name=product_id]')) continue;
          const parts = [...card.querySelectorAll(':scope > p')];
          card.setAttribute('data-product-card', '');
          parts[0]?.setAttribute('data-category', '');
          parts[1]?.setAttribute('data-price', '');
          parts[2]?.querySelector('span')?.setAttribute('data-stock', '');
        }
        for (const alert of root.querySelectorAll(':scope > .flash.error')) {
          alert.setAttribute('data-auth-error', '');
        }
        for (const hint of root.querySelectorAll('div[style*="grid-template-columns"] > p')) {
          hint.setAttribute('data-search-notice', '');
        }
    }""")


def catalog(products, keyword="", category="全部"):
    rows = [
        SimpleNamespace(id=f"sandbox-product-{i}", name=name, category=group, price=price, stock=stock)
        for i, (name, group, price, stock) in enumerate(products)
    ]
    with app.test_request_context("/"):
        return render_template("index.html", products=rows, categories=["全部", "耳机", "手机"],
                               keyword=keyword, selected_category=category)


def test(page):
    records = []

    def check(name, spec, html, path, truth):
        page.set_content(html)
        map_flask_fields(page)
        actual = observe_requirements(page, "https://fixture.test" + path, spec)
        records.append(dict(name=name, expected=truth, actual=actual))
        assert actual is truth, name

    for j in range(4):
        name = f"新目录商品 {j}"
        other = f"同类新商品 {j}"
        price = 3199.02 + j
        availability = Requirement("availability", item=name)
        check("stock_correct", availability, catalog([(name, "耳机", price, 0)], keyword=name), "/", True)
        check("stock_available", availability, catalog([(name, "耳机", price, j + 5)], keyword=name), "/", False)
        stock_count = Requirement("product_stock", item=name, category="耳机", price=f"¥{price:.2f}", stock=j + 5)
        check("inventory_exact", stock_count, catalog([(name, "耳机", price, j + 5)]), "/", True)
        check("inventory_wrong", stock_count, catalog([(name, "耳机", price, j + 50)]), "/", False)
        category = Requirement("category", item=name, category="耳机", count=2)
        right = [(other, "耳机", price + 2, 1), (name, "耳机", price, 1)]
        wrong = [(other, "手机", price + 2, 1), (name, "耳机", price, 1)]
        check("category_correct", category, catalog(right, category="耳机"), "/", True)
        check("category_wrong", category, catalog(wrong, category="耳机"), "/", False)

    search = Requirement("empty_search", notice="没有找到匹配的商品")
    check("no_search_results", search, catalog([], keyword="不存在"), "/", True)
    check("unexpected_search_result", search, catalog([("并非空结果", "耳机", 21.0, 1)]), "/", False)

    guest = app.test_client()
    response = guest.get("/checkout", follow_redirects=True)
    checkout = Requirement("login", notice="请先登录后再下单")
    check("guest_goes_to_login", checkout, response.get_data(as_text=True), response.request.path, True)
    check("login_only_in_query", checkout, response.get_data(as_text=True), "/?next=/login", False)

    guest = app.test_client()
    response = guest.post("/login", data={"username": "isolated_fixture_user", "password": "incorrect_fixture_password"})
    login = Requirement("login", notice="用户名或密码错误")
    check("wrong_credentials", login, response.get_data(as_text=True), response.request.path, True)
    response = guest.post("/login", data={"username": "", "password": ""})
    check("unrelated_validation_error", login, response.get_data(as_text=True), response.request.path, False)
    return records


if __name__ == "__main__":
    cache = Path.home() / "AppData" / "Local" / "ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context()
            context.route("**/*", lambda route: route.abort())
            records = test(context.new_page())
        finally:
            browser.close()
    print(dict(Counter((r["expected"], r["actual"]) for r in records)))
    (HERE / "flask_template_checks.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")
