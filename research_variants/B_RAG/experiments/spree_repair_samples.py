"""Expanded local Spree functional-test fault fixtures, separate from the pilot."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    system: str
    name: str
    source: str
    faults: dict
    contract: str | None = None


def inject_fault(source, fault):
    edits = (fault,) if isinstance(fault[0], str) else fault
    edited_lines = set()
    for old, new in edits:
        if source.count(old) != 1 or old == new or "\n" in old or "\n" in new:
            raise ValueError(f"Expected one editable anchor for {old!r}")
        line_number = source[:source.index(old)].count("\n")
        if line_number in edited_lines:
            raise ValueError(f"Multiple fault edits on line {line_number + 1}")
        edited_lines.add(line_number)
        source = source.replace(old, new, 1)
    return source, len(edited_lines)


def expanded_spree_scenarios(base_url):
    product_link = 'page.locator(\'main a[href*="/products/automatic-espresso-machine"]\').first'
    cart_setup = ('    add_product_to_cart(page)\n'
                  '    open_page(page, "/cart")\n'
                  '    cart = page.locator("main")\n')
    quantity = 'cart.get_by_role("button", name="Increase quantity").locator("..")'
    specs = (
        ("home_catalog_link", "", '', 'page.locator(\'a[href$="/products"]\').first',
         "首页导航提供商品目录入口。"),
        ("catalog_espresso_card", "/products", '', product_link,
         "目录中可见 Automatic Espresso Machine 的商品链接。"),
        ("catalog_search_button", "/products", '', 'page.get_by_role("button", name="Open search")',
         "商品目录提供可见的 Open search 按钮。"),
        ("search_matching_card", "/products?q=Espresso", '', product_link,
         "搜索 Espresso 后可见对应商品链接。"),
        ("search_zero_results", "/products?q=zzzz-not-exist-product", '',
         'page.get_by_text("No products found", exact=True)', "无匹配关键词时显示 No products found。"),
        ("search_empty_input", "/products", '    page.get_by_role("button", name="Open search").click()\n',
         'page.get_by_placeholder("Search...")', "打开搜索后可见 Search... 输入框。"),
        ("empty_cart_continue_shopping", "/cart", '',
         'page.get_by_role("link", name="Continue Shopping").first', "空购物车提供继续购物链接。"),
        ("cart_drawer_checkout_entry", "/products/automatic-espresso-machine", '    add_product_to_cart(page)\n',
         'page.get_by_role("dialog").get_by_role("link", name="Checkout", exact=True)',
         "添加商品后购物车弹窗提供 Checkout 链接。"),
        ("cart_quantity_increment", "/cart", cart_setup + f'    {quantity}.get_by_text("1", exact=True).wait_for()\n'
         '    cart.get_by_role("button", name="Increase quantity").click()\n',
         f'{quantity}.get_by_text("2", exact=True)', "增量后购物车数量由 1 变为 2。"),
        ("cart_quantity_decrement", "/cart", cart_setup + '    cart.get_by_role("button", name="Increase quantity").click()\n'
         f'    {quantity}.get_by_text("2", exact=True).wait_for()\n'
         '    cart.get_by_role("button", name="Decrease quantity").click()\n',
         f'{quantity}.get_by_text("1", exact=True)', "减量后购物车数量由 2 变回 1。"),
        ("cart_remove_product", "/cart", cart_setup +
         '    cart.get_by_role("button", name="Remove Automatic Espresso Machine", exact=True).click()\n',
         'cart.get_by_role("heading", name="Your cart is empty")', "移除最后一件商品后提示购物车为空。"),
        ("cart_refresh_preserves_item", "/cart", cart_setup + '    page.reload(wait_until="domcontentloaded")\n',
         'cart.get_by_text("Automatic Espresso Machine", exact=True)', "刷新后保留已加入购物车的商品。"),
    )
    for name, route, setup, locator, contract in specs:
        target_line = f"    target = {locator}"
        visibility = "    assert target.is_visible()"
        search_check = ('    target.click()\n    page.get_by_placeholder("Search...").wait_for(timeout=3000)\n'
                        if name == "catalog_search_button" else "")
        source = f'''from urllib.parse import urlsplit
from framework.code_gen.spree_workflows import add_product_to_cart, open_page

def check(page):
    fixture = {{"route": {route!r}}}
    url = {base_url!r} + fixture["route"]
    response = page.goto(url, wait_until="domcontentloaded")
    assert response and response.ok and urlsplit(page.url).path == urlsplit(url).path
{setup}    page.evaluate("""() => {{
        const signal = document.createElement('span');
        signal.id = 'repair-fixture-ready'; signal.hidden = true;
        document.body.appendChild(signal);
        setTimeout(() => {{ signal.hidden = false; signal.textContent = 'Ready'; }}, 180);
    }}""")
    page.locator("#repair-fixture-ready").wait_for(timeout=1000)
{target_line}
    target.wait_for(timeout=3000)
{visibility}
{search_check}'''
        locator_fault = (target_line, '    target = page.locator("[data-retired-test-id]")')
        assertion_fault = (visibility, "    assert not target.is_visible()")
        faults = {
            "locator": locator_fault,
            "stale_dom_path": (target_line, target_line + '.locator("xpath=./legacy-slot")'),
            "timeout": ('wait_for(timeout=1000)', 'wait_for(timeout=2)'),
            "assertion": assertion_fault,
            "data": ('fixture["route"]', 'fixture["missing_route"]'),
            "navigation": ('page.goto(url,',
                           f'page.goto({base_url!r} + "/products/no-such-sample-product",'),
            "syntax": ('def check(page):', 'def check(page)'),
            "import": ('from urllib.parse import urlsplit', 'from urllib.parze import urlsplit'),
            "locator_and_assertion": (locator_fault, assertion_fault),
        }
        yield Scenario("Spree", name, source, faults, contract)
