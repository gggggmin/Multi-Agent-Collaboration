"""Business contracts for product-search, inventory, authentication and category results."""
from dataclasses import dataclass
from decimal import Decimal
from html import escape
import re
from urllib.parse import urlsplit

from field_gate import currency_value

ROOT = ":is(main, [data-business-root])"


@dataclass(frozen=True)
class Requirement:
    kind: str
    item: str = ""
    category: str = ""
    price: str = ""
    stock: int = 0
    notice: str = ""
    count: int = 0


def requirement_for(row):
    task = row["id"]
    text = row["contract"]
    if task.startswith("F1_"):
        match = re.search(r"商品名精确等于 (.+?) 且价格精确等于 (¥\d+\.\d{2})", text)
        return Requirement("product", item=match[1], price=match[2])
    if task.startswith("F5_"):
        match = re.search(r"分类 '(.+?)'.+?定位 '(.+?)'.+?价格精确为 (¥\d+\.\d{2}) 且库存包含 (\d+|无货)", text)
        return Requirement("product_stock", category=match[1], item=match[2],
                           price=match[3], stock=0 if match[4] == "无货" else int(match[4]))
    explicit = {
        "F4_01_p003_disabled": Requirement("availability", item="ThinkPad X1 Carbon"),
        "F4_02_p008_disabled": Requirement("availability", item="AirPods Pro 3", notice="暂时缺货"),
        "F4_03_empty_search": Requirement("empty_search", notice="没有找到匹配的商品"),
        "F4_05_login_wrong_pwd": Requirement("login", notice="用户名或密码错误"),
        "F4_06_checkout_requires_login": Requirement("login", notice="请先登录后再下单"),
        "F4_07_category_filter_earphone": Requirement(
            "category", item="Sony WH-1000XM6", category="耳机", count=2,
        ),
    }
    return explicit.get(task)


def unique_text(root, selector):
    field = root.locator(selector)
    return field.inner_text(timeout=1000).strip() if field.count() == 1 and field.is_visible() else None


def observe_requirements(page, url, spec):
    """Return the truth of the trusted fields at the current step."""
    rows = page.locator(f'{ROOT} [data-product-card]')
    if spec.kind == "login":
        return (
            urlsplit(url).path == "/login"
            and unique_text(page, f'{ROOT} [data-auth-error]') == spec.notice
        )
    if spec.kind == "empty_search":
        return rows.count() == 0 and unique_text(page, f"{ROOT} [data-search-notice]") == spec.notice
    if spec.kind == "category":
        return (
            rows.count() == spec.count
            and all(unique_text(row, "[data-category]") == spec.category for row in rows.all())
            and sum(unique_text(row, "h3") == spec.item for row in rows.all()) == 1
        )
    matches = [row for row in rows.all() if unique_text(row, "h3") == spec.item]
    if len(matches) != 1:
        return False
    card = matches[0]
    if spec.kind == "availability":
        button = card.locator("button")
        return (
            unique_text(card, "[data-stock]") == "无货"
            and button.count() == 1 and button.is_visible()
            and button.is_disabled(timeout=1000)
            and (not spec.notice or unique_text(card, "button") == spec.notice)
        )
    amount = unique_text(card, "[data-price]")
    if amount is None or currency_value(amount) != currency_value(spec.price):
        return False
    if spec.kind == "product":
        return True
    expected_stock = str(spec.stock) if spec.stock else "无货"
    return unique_text(card, "[data-stock]") == expected_stock and (
        spec.category == "全部" or unique_text(card, "[data-category]") == spec.category
    )


def product(name, category="笔记本", price="¥1650.00", stock="11", *, button="enabled", label=None):
    return {
        "name": name, "category": category, "price": price, "stock": stock,
        "button": button, "label": label if label is not None else (
            "暂时缺货" if button == "disabled" else "加入购物车"
        ),
    }


def fixture(*rows, name, expected, path="/", keyword="", notice="", error="", aside="", layout="default"):
    return dict(rows=list(rows), name=name, expected=expected, path=path, keyword=keyword,
                notice=notice, error=error, aside=aside, layout=layout)


def render(case):
    cards = []
    for p in case["rows"]:
        stock = f'库存: <span data-stock>{escape(p["stock"])}</span>'
        button = "" if p["button"] == "missing" else (
            '<button' + (' disabled' if p["button"] == "disabled" else '')
            + '>' + escape(p["label"]) + '</button>'
        )
        cards.append(
            '<div class="card" data-product-card>'
            f'<h3>{escape(p["name"])}</h3><p data-category>{escape(p["category"])}</p>'
            f'<p data-price>{escape(p["price"])}</p><p>{stock}</p>{button}</div>'
        )
    hint = (
        f'<p data-search-notice>{escape(case["notice"])}</p>' if case["notice"] else ""
    )
    error = (
        f'<p class="flash error" data-auth-error>{escape(case["error"])}</p>' if case["error"] else ""
    )
    side = f'<aside>{escape(case["aside"])}</aside>'
    cards_html = "".join(cards)
    if case["layout"] == "reordered":
        cards_html = f'<section aria-label="商品结果">{cards_html}</section>'
        content = side + error + hint + cards_html
    else:
        content = error + cards_html + hint + side
    return f'<main><input name="keyword" value="{escape(case["keyword"], quote=True)}">{content}</main>'


def gate_cases(spec):
    if spec.kind == "login":
        return [
            fixture(name="known_login_error", path="/login", error=spec.notice, expected=True),
            fixture(name="different_login_error", path="/login", error="系统错误", expected=False),
            fixture(name="wrong_redirect", path="/login/help", error=spec.notice, expected=False),
            fixture(name="notice_outside_alert", path="/login", aside=spec.notice, expected=False),
        ]
    if spec.kind == "empty_search":
        return [
            fixture(name="empty_page", notice=spec.notice, expected=True),
            fixture(product("已存在商品"), name="results_present", notice=spec.notice, expected=False),
            fixture(name="notice_in_footer", aside=spec.notice, expected=False),
        ]
    if spec.kind == "category":
        other = product("同类商品", spec.category)
        return [
            fixture(product(spec.item, spec.category), other, name="correct_category", expected=True),
            fixture(product("其他商品", "手机"), other, name="target_outside_results", aside=spec.item, expected=False),
            fixture(product(spec.item, "手机"), other, name="wrong_category", expected=False),
            fixture(product(spec.item, spec.category), name="wrong_count", expected=False),
        ]
    if spec.kind == "availability":
        sold_out = product(spec.item, stock="无货", button="disabled")
        return [
            fixture(sold_out, name="out_of_stock", keyword=spec.item, expected=True),
            fixture(product(spec.item, stock="32"), name="wrong_stock", keyword=spec.item, expected=False),
            fixture(dict(sold_out, button="missing"), name="missing_button", keyword=spec.item, expected=False),
            fixture(dict(sold_out, button="enabled"), name="still_buyable", keyword=spec.item, expected=False),
        ]

    category = spec.category if spec.category and spec.category != "全部" else "笔记本"
    stock = str(spec.stock) if spec.stock else ("无货" if spec.kind == "product_stock" else "5")
    correct = product(spec.item, category, spec.price, stock)
    different_price = f"¥{currency_value(spec.price) + Decimal('.19'):.2f}"
    cases = [
        fixture(correct, name="correct_product", expected=True),
        fixture(dict(correct, name=spec.item + " Plus"), name="wrong_title", expected=False),
        fixture(dict(correct, price=different_price), name="wrong_price", expected=False),
        fixture(dict(correct, price=spec.price + "起"), name="range_is_not_precise", expected=False),
    ]
    if spec.kind == "product_stock":
        cases.append(fixture(dict(correct, stock="1" + stock if spec.stock else "5"),
                             name="wrong_inventory_quantity", expected=False))
    return cases
