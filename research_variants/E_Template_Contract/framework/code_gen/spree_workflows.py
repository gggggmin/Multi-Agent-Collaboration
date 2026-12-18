"""Bind audited Spree requirements to maintained browser workflows."""

import re
from decimal import Decimal
from urllib.parse import quote

from playwright.sync_api import expect

from config import SPREE_STOREFRONT_URL
from framework.code_gen.test_agent import TestAgent


ESPRESSO = "Automatic Espresso Machine"
PRODUCT = "/products/automatic-espresso-machine"
PRODUCT_LINK = f'a[href*="{PRODUCT}"]'


def open_page(page, route):
    response = page.goto(SPREE_STOREFRONT_URL + route, wait_until="domcontentloaded")
    assert response is not None and response.ok, f"Storefront request failed for {route}"


def browse_catalog(page):
    open_page(page, "/products")
    expect(page.locator(f'main {PRODUCT_LINK}').first).to_be_visible()


def open_home(page):
    open_page(page, "")
    expect(page.locator("header")).to_be_visible()
    expect(page.locator('a[href$="/products"]').first).to_be_visible()


def open_product_detail(page):
    browse_catalog(page)
    page.locator(f'main {PRODUCT_LINK}').first.click()
    expect(page.get_by_role("heading", level=1, name=ESPRESSO)).to_be_visible()


def submit_search(page, query):
    open_page(page, "/products")
    page.get_by_role("button", name="Open search").click()
    search = page.get_by_placeholder("Search...")
    search.fill(query)
    search.press("Enter")
    expect(page).to_have_url(re.compile(r"/products\?q=" + re.escape(quote(query)) + r"(?:&|$)"))


def search_existing_product(page):
    submit_search(page, "Espresso")
    result = page.locator(f'main {PRODUCT_LINK}').first
    expect(result.get_by_role("heading", name=ESPRESSO)).to_be_visible()
    expect(result).to_contain_text(re.compile(r"\$\s*\d"))


def search_missing_product(page):
    submit_search(page, "zzzz-not-exist-product")
    expect(page.get_by_text("No products found", exact=True)).to_be_visible()
    expect(page.locator('main a[href*="/products/"]')).to_have_count(0)


def submit_empty_search(page):
    browse_catalog(page)
    address = page.url
    page.get_by_role("button", name="Open search").click()
    search = page.get_by_placeholder("Search...")
    expect(search).to_have_value("")
    search.press("Enter")
    expect(page).to_have_url(address)
    expect(page.locator(f'main {PRODUCT_LINK}').first).to_be_visible()


def add_product_to_cart(page):
    open_page(page, PRODUCT)
    page.get_by_role("button", name="Add to Cart").first.click()
    cart = page.get_by_role("dialog")
    expect(cart.get_by_text(ESPRESSO, exact=True)).to_be_visible()
    picker = cart.get_by_role("button", name="Increase quantity").locator("..")
    expect(picker.get_by_text("1", exact=True)).to_be_visible()


def show_empty_cart(page):
    open_page(page, "/cart")
    expect(page.get_by_text("Your cart is empty", exact=True).first).to_be_visible()
    expect(page.get_by_role("link", name="Continue Shopping").first).to_be_visible()


def preserve_cart_on_refresh(page):
    add_product_to_cart(page)
    open_page(page, "/cart")
    page.reload(wait_until="domcontentloaded")
    cart = page.locator("main")
    expect(cart.get_by_text(ESPRESSO, exact=True)).to_be_visible()
    picker = cart.get_by_role("button", name="Increase quantity").locator("..")
    expect(picker.get_by_text("1", exact=True)).to_be_visible()


def open_populated_cart(page):
    add_product_to_cart(page)
    open_page(page, "/cart")
    cart = page.locator("main")
    expect(cart.get_by_role("heading", name="Shopping Cart")).to_be_visible()
    return cart


def expect_cart_amount(cart, quantity, unit_price):
    increment = cart.get_by_role("button", name="Increase quantity")
    expect(increment.locator("..").get_by_text(str(quantity), exact=True)).to_be_visible()
    amount = f"${unit_price * quantity:,.2f}"
    for label in ("Subtotal", "Total"):
        row = cart.locator("dt").get_by_text(label, exact=True).locator("..")
        expect(row.locator("dd")).to_have_text(amount)


def single_item_price(cart):
    subtotal = cart.locator("dt").get_by_text("Subtotal", exact=True).locator("..").locator("dd")
    return Decimal(subtotal.inner_text().strip().removeprefix("$").replace(",", ""))


def increase_cart_quantity(page):
    cart = open_populated_cart(page)
    unit_price = single_item_price(cart)
    expect_cart_amount(cart, 1, unit_price)
    cart.get_by_role("button", name="Increase quantity").click()
    expect_cart_amount(cart, 2, unit_price)


def decrease_cart_quantity(page):
    cart = open_populated_cart(page)
    unit_price = single_item_price(cart)
    cart.get_by_role("button", name="Increase quantity").click()
    expect_cart_amount(cart, 2, unit_price)
    cart.get_by_role("button", name="Decrease quantity").click()
    expect_cart_amount(cart, 1, unit_price)


def remove_cart_product(page):
    cart = open_populated_cart(page)
    cart.get_by_role("button", name=f"Remove {ESPRESSO}", exact=True).click()
    expect(cart.get_by_text(ESPRESSO, exact=True)).to_have_count(0)
    expect(cart.get_by_role("heading", name="Your cart is empty")).to_be_visible()
    expect(cart.get_by_role("link", name="Continue Shopping")).to_be_visible()


WORKFLOWS = {
    ("product", "访问默认商城首页"): open_home,
    ("product", "浏览商品目录"): browse_catalog,
    ("product", "进入商品详情页"): open_product_detail,
    ("search", "关键词搜索商品"): search_existing_product,
    ("search", "搜索不存在的关键词"): search_missing_product,
    ("search", "空关键词搜索"): submit_empty_search,
    ("cart", "添加单个商品到购物车"): add_product_to_cart,
    ("cart", "增加购物车商品数量"): increase_cart_quantity,
    ("cart", "减少购物车商品数量"): decrease_cart_quantity,
    ("cart", "删除购物车商品"): remove_cart_product,
    ("cart", "查看空购物车"): show_empty_cart,
    ("cart", "购物车状态刷新后保持"): preserve_cart_on_refresh,
}


def resolve_workflow(module, case):
    reference = case.get("requirement_refs") or case.get("requirement") or case.get("title") or ""
    references = [reference] if isinstance(reference, str) else reference
    if not isinstance(references, list):
        return None
    matches = {
        WORKFLOWS.get((module, re.sub(r"^功能\s*\d+\s*[:：]\s*", "", ref.strip())))
        for ref in references if isinstance(ref, str)
    }
    return matches.pop() if len(matches) == 1 else None


class SpreeTestAgent(TestAgent):
    """Instantiate audited recipes and report cases with no executable adapter."""

    def generate(self, cases, page_files, output_dir):
        self.status = {
            "mode": "spree_requirement_workflows",
            "adapter_source": __file__,
            "mapped": [],
            "not_executed": [],
        }
        self._write_conftest(output_dir, reset_target=False)
        paths = []
        for module, group in self._group_by_module(cases).items():
            lines = ["import pytest", "from framework.code_gen import spree_workflows", ""]
            selected = set()
            for case in group:
                workflow = resolve_workflow(module, case)
                case_id = str(case.get("test_id", ""))
                row = {"module": module, "test_id": case_id, "title": case.get("title", "")}
                if workflow is None or workflow in selected:
                    reason = "no_matching_workflow" if workflow is None else "workflow_already_covered"
                    self.status["not_executed"].append({**row, "reason": reason})
                    continue
                selected.add(workflow)
                name = workflow.__name__
                self.status["mapped"].append({**row, "pytest_node": f"test_{module}.py::test_{name}"})
                lines.extend([
                    f"@pytest.mark.test_id({case_id!r})",
                    f"def test_{name}(page):",
                    f"    spree_workflows.{name}(page)",
                    "",
                ])
            if selected:
                paths.append(self._write_file(output_dir, module, "\n".join(lines)))
        return paths
