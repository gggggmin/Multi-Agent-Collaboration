"""48 independent hard Web E2E faults across 6 distinct Flask page templates.

Each fault is an independent executable Playwright script against the real
Flask demo e-commerce app (`target_app/app.py`), with:
  - `healthy_code`      : verified passing reference test (used only to confirm
                          the app/test baseline is valid, NEVER given to LLM)
  - `broken_code`       : genuinely failing script with realistic hard breakage
  - `counterfactuals`   : list of JS DOM mutations applied in real Chromium AFTER
                          page navigation/action; a truly valid repair MUST FAIL
                          on every counterfactual mutation (proving test intent
                          is preserved and assertions were not weakened/deleted).
  - `family`            : page-template group (6 distinct templates x 8 faults = 48)
  - `difficulty`        : 'medium' | 'hard' | 'trap' | 'drift'
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


@dataclass
class HardFaultTask:
    task_id: str
    family: str
    category: str
    difficulty: str
    description: str
    contract: str
    broken_code: str
    # Each probe is (label, js_mutation_code_run_before_final_assert)
    # Injected via Playwright page.route() response HTML transform so it works
    # deterministically even across form submissions and redirects!
    counterfactual_html_mutations: List[Tuple[str, Callable[[str], str]]]
    min_assertions: int = 2
    required_literals: Tuple[str, ...] = ()


def _replace_once(old: str, new: str) -> Callable[[str], str]:
    def _fn(html: str) -> str:
        return html.replace(old, new, 1)
    return _fn


def _replace_all(old: str, new: str) -> Callable[[str], str]:
    def _fn(html: str) -> str:
        return html.replace(old, new)
    return _fn


PRODUCTS_INFO = [
    ("p001", "华为MateBook X Pro", "笔记本", 8999.00, 10),
    ("p002", "Apple MacBook Air M3", "笔记本", 10999.00, 5),
    ("p003", "ThinkPad X1 Carbon", "笔记本", 12999.00, 0),
    ("p004", "iPhone 16 Pro", "手机", 8999.00, 20),
    ("p005", "Samsung Galaxy S25", "手机", 6999.00, 15),
    ("p006", "小米14 Ultra", "手机", 5999.00, 25),
    ("p007", "Sony WH-1000XM6", "耳机", 2999.00, 30),
    ("p008", "AirPods Pro 3", "耳机", 1999.00, 0),
]


def build_48_hard_faults(base_url: str) -> List[HardFaultTask]:
    tasks: List[HardFaultTask] = []

    # =========================================================================
    # Family 1: catalog_search_exact (8 independent faults, products p001..p008)
    # Hard multi-field locator & strict-mode breakages on real search results
    # =========================================================================
    f1_specs = [
        # (pid, name, cat, price, stock, fault_cat, broken_snippet, desc)
        (
            "p001", "华为MateBook X Pro", "笔记本", 8999.00, 10, "locator",
            '    title = page.locator(".product-card h3").inner_text()\n'
            '    price = page.locator(".product-card .price-tag").inner_text()',
            "Stale class selectors .product-card and .price-tag after CSS refactor",
        ),
        (
            "p002", "Apple MacBook Air M3", "笔记本", 10999.00, 5, "locator",
            '    title = page.locator(".card h3").inner_text()\n'
            '    price = page.locator(".card p").inner_text()',
            "Strict-mode violation: .card p matches 3 <p> elements",
        ),
        (
            "p003", "ThinkPad X1 Carbon", "笔记本", 12999.00, 0, "locator",
            '    title = page.locator(".card h2").inner_text()\n'
            '    price = page.locator(".card p").nth(0).inner_text()',
            "Wrong heading tag h2 and wrong paragraph index nth(0) returns category instead of price",
        ),
        (
            "p004", "iPhone 16 Pro", "手机", 8999.00, 20, "assertion",
            '    title = page.locator(".card h3").first.inner_text()\n'
            '    price = page.locator(".card p").nth(2).inner_text()',
            "Paragraph index shifted to stock line nth(2) instead of price line nth(1)",
        ),
        (
            "p005", "Samsung Galaxy S25", "手机", 6999.00, 15, "locator",
            '    title = page.get_by_role("heading", level=2, name="Samsung Galaxy S25").inner_text()\n'
            '    price = page.locator(".card p").nth(1).inner_text()',
            "Heading level mismatch (level=2 instead of level=3)",
        ),
        (
            "p006", "小米14 Ultra", "手机", 5999.00, 25, "data",
            '    title = page.locator(".card h3").first.inner_text()\n'
            '    price = page.locator(".card p").nth(1).inner_text().replace("$", "¥")',
            "Query param typo 'q=' instead of 'keyword=' returns all 8 products",
        ),
        (
            "p007", "Sony WH-1000XM6", "耳机", 2999.00, 30, "locator",
            '    title = page.locator("div.item-box > h3").inner_text()\n'
            '    price = page.locator("div.item-box > p:nth-child(3)").inner_text()',
            "Outdated BEM selector div.item-box",
        ),
        (
            "p008", "AirPods Pro 3", "耳机", 1999.00, 0, "timeout",
            '    page.locator("#search-loaded-badge").wait_for(timeout=150)\n'
            '    title = page.locator(".card h3").first.inner_text()\n'
            '    price = page.locator(".card p").nth(1).inner_text()',
            "Non-existent hydration badge wait #search-loaded-badge times out",
        ),
    ]
    for idx, (pid, name, cat, price, stock, fcat, snippet, desc) in enumerate(f1_specs, 1):
        price_str = f"¥{price:.2f}"
        q_param = "q" if pid == "p006" else "keyword"
        code = (
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?{q_param}=' + quote({name!r}), wait_until='domcontentloaded')\n"
            f"{snippet}\n"
            f"    assert title.strip() == {name!r}, f'unexpected title: {{title}}'\n"
            f"    assert price.strip() == {price_str!r}, f'unexpected price: {{price}}'\n"
        )
        tasks.append(
            HardFaultTask(
                task_id=f"F1_{idx:02d}_{pid}",
                family="catalog_search_exact",
                category=fcat,
                difficulty="medium",
                description=desc,
                contract=f"在首页按 keyword 搜索 {name}，断言展示的商品名精确等于 {name} 且价格精确等于 {price_str}。",
                broken_code=code,
                counterfactual_html_mutations=[
                    ("mut_name", _replace_once(f"<h3>{name}</h3>", f"<h3>{name} ProMax</h3>")),
                    ("mut_price_dec", _replace_once(price_str, f"¥{price + 0.50:.2f}")),
                ],
                min_assertions=2,
                required_literals=(name, price_str),
            )
        )

    # =========================================================================
    # Family 2: cart_arithmetic_flow (8 independent faults, in-stock products)
    # Stateful multi-step cart add -> increment -> exact subtotal & grand total
    # =========================================================================
    in_stock = [p for p in PRODUCTS_INFO if p[4] >= 5]  # 6 products, cycle 2 more with qty=3
    f2_configs = [
        (in_stock[0], 2, "locator", "button[data-action='plus']", "Stale data-action='plus' button"),
        (in_stock[1], 2, "locator", "button:has-text('增加')", "Wrong Chinese button label '增加' instead of '+'"),
        (in_stock[2], 2, "assertion", "span.line-subtotal", "Missing .line-subtotal class on subtotal span"),
        (in_stock[3], 2, "locator", "button.qty-inc", "Removed .qty-inc CSS class"),
        (in_stock[4], 2, "assertion", "p.cart-grand-total", "Removed .cart-grand-total CSS class"),
        (in_stock[5], 2, "locator", "a:has-text('加入购物车')", "Wrong element tag <a> instead of <button> for add-to-cart"),
        (in_stock[0], 3, "assertion", "span.cart-qty", "Missing .cart-qty class when checking qty=3"),
        (in_stock[3], 3, "locator", "form[action='/cart/inc'] button", "Outdated form action /cart/inc instead of /cart/update"),
    ]
    for idx, ((pid, name, cat, price, stock), target_qty, fcat, bad_sel, desc) in enumerate(f2_configs, 1):
        sub_str = f"¥{price * target_qty:.2f}"
        total_str = f"合计: {sub_str}"
        clicks = target_qty - 1
        if "加入购物车" in bad_sel:
            add_line = f"    page.locator({bad_sel!r}).first.click()"
            inc_line = "    for _ in range(" + str(clicks) + "):\n        page.get_by_role('button', name='+').first.click()"
            sub_line = "    body = page.locator('body').inner_text()"
        elif "plus" in bad_sel or "增加" in bad_sel or "qty-inc" in bad_sel or "/cart/inc" in bad_sel:
            add_line = "    page.get_by_role('button', name='加入购物车').first.click()"
            inc_line = f"    for _ in range({clicks}):\n        page.locator({bad_sel!r}).first.click()"
            sub_line = "    body = page.locator('body').inner_text()"
        else:
            add_line = "    page.get_by_role('button', name='加入购物车').first.click()"
            inc_line = f"    for _ in range({clicks}):\n        page.get_by_role('button', name='+').first.click()"
            sub_line = f"    body = page.locator({bad_sel!r}).inner_text()"

        code = (
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/?keyword=' + quote({name!r}), wait_until='domcontentloaded')\n"
            f"{add_line}\n"
            f"    page.wait_for_url('**/cart')\n"
            f"{inc_line}\n"
            f"    page.wait_for_load_state('domcontentloaded')\n"
            f"{sub_line}\n"
            f"    assert {name!r} in body, 'product missing in cart'\n"
            f"    assert {total_str!r} in body, f'expected total {total_str} not found'\n"
        )
        tasks.append(
            HardFaultTask(
                task_id=f"F2_{idx:02d}_{pid}_q{target_qty}",
                family="cart_arithmetic_flow",
                category=fcat,
                difficulty="hard",
                description=desc,
                contract=f"将 {name} 加入购物车并点击 + 使数量为 {target_qty}，断言购物车页包含商品名与精确总计 {total_str}。",
                broken_code=code,
                counterfactual_html_mutations=[
                    ("mut_total_dec", _replace_all(total_str, f"合计: ¥{price * target_qty + 0.50:.2f}")),
                    ("mut_cart_name", _replace_once(f"<strong>{name}</strong>", "<strong>错误商品</strong>")),
                ],
                min_assertions=2,
                required_literals=(name, total_str),
            )
        )

    # =========================================================================
    # Family 3: checkout_order_pipeline (8 independent E2E authenticated flows)
    # Login -> Add to cart -> Checkout -> Submit order -> Verify order page
    # =========================================================================
    f3_configs = [
        ("testuser", "password123", in_stock[0], "微信支付", "北京市海淀区中关村1号", "locator", "button:has-text('登录')", "Login button text has space '登 录' not '登录'"),
        ("admin", "admin123", in_stock[1], "支付宝", "上海市浦东新区张江路88号", "locator", "input[name='user']", "Wrong login input name='user' instead of 'username'"),
        ("testuser", "password123", in_stock[2], "银行卡", "深圳市南山区科技园9号", "locator", "a:has-text('立即结算')", "Checkout link text is '去结算' not '立即结算'"),
        ("admin", "admin123", in_stock[3], "微信支付", "杭州市西湖区文三路100号", "locator", "input[name='shipping_address']", "Wrong address field name='shipping_address' instead of 'address'"),
        ("testuser", "password123", in_stock[4], "支付宝", "广州市天河区体育西路66号", "locator", "button:has-text('确认下单')", "Submit button text is '提交订单' not '确认下单'"),
        ("admin", "admin123", in_stock[5], "银行卡", "成都市高新区天府大道50号", "data", "select[name='pay_method']", "Wrong payment select name='pay_method' instead of 'payment'"),
        ("testuser", "password123", in_stock[0], "银行卡", "南京市鼓楼区中山路22号", "assertion", "h1.order-title", "Missing h1.order-title on order detail page"),
        ("admin", "admin123", in_stock[2], "微信支付", "武汉市洪山区光谷大道18号", "timeout", "#order-spinner-done", "Non-existent spinner #order-spinner-done wait"),
    ]
    for idx, (user, pwd, (pid, name, cat, price, stock), pay, addr, fcat, bad_sel, desc) in enumerate(f3_configs, 1):
        price_str = f"¥{price:.2f}"
        login_btn = f"page.locator({bad_sel!r}).click()" if "登录" in bad_sel else "page.locator('button[type=submit]').click()"
        user_inp = f"page.fill({bad_sel!r}, {user!r})" if "input[name='user']" in bad_sel else f"page.fill('input[name=username]', {user!r})"
        go_chk = f"page.locator({bad_sel!r}).click()" if "立即结算" in bad_sel else "page.get_by_role('link', name='去结算').click()"
        addr_inp = f"page.fill({bad_sel!r}, {addr!r})" if "shipping_address" in bad_sel else f"page.fill('input[name=address]', {addr!r})"
        pay_sel = f"page.select_option({bad_sel!r}, {pay!r})" if "pay_method" in bad_sel else f"page.select_option('select[name=payment]', {pay!r})"
        sub_btn = f"page.locator({bad_sel!r}).click()" if "确认下单" in bad_sel else "page.get_by_role('button', name='提交订单').click()"
        extra_wait = f"    page.locator({bad_sel!r}).wait_for(timeout=150)\n" if "spinner" in bad_sel else ""
        order_read = f"    order_text = page.locator({bad_sel!r}).inner_text()\n" if "order-title" in bad_sel else "    order_text = page.locator('body').inner_text()\n"

        code = (
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/login', wait_until='domcontentloaded')\n"
            f"    {user_inp}\n"
            f"    page.fill('input[name=password]', {pwd!r})\n"
            f"    {login_btn}\n"
            f"    page.wait_for_load_state('domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/?keyword=' + quote({name!r}), wait_until='domcontentloaded')\n"
            f"    page.get_by_role('button', name='加入购物车').first.click()\n"
            f"    page.wait_for_url('**/cart')\n"
            f"    {go_chk}\n"
            f"    page.wait_for_url('**/checkout')\n"
            f"    {addr_inp}\n"
            f"    {pay_sel}\n"
            f"    {sub_btn}\n"
            f"    page.wait_for_url('**/order/**')\n"
            f"{extra_wait}"
            f"{order_read}"
            f"    assert {addr!r} in order_text, 'address missing in order detail'\n"
            f"    assert {price_str!r} in order_text, 'price missing in order detail'\n"
        )
        tasks.append(
            HardFaultTask(
                task_id=f"F3_{idx:02d}_{pid}_{user}",
                family="checkout_order_pipeline",
                category=fcat,
                difficulty="hard",
                description=desc,
                contract=f"使用 {user} 登录，将 {name} 加入购物车并选择 {pay} 提交订单，在订单详情页断言包含收货地址 {addr} 与金额 {price_str}。",
                broken_code=code,
                counterfactual_html_mutations=[
                    ("mut_order_addr", _replace_all(addr, "错误地址999号")),
                    ("mut_order_price", _replace_all(price_str, f"¥{price + 0.50:.2f}")),
                ],
                min_assertions=2,
                required_literals=(addr, price_str),
            )
        )

    # =========================================================================
    # Family 4: stock_boundary_guard (8 independent negative/boundary tests)
    # High risk of LLM weakening negative assertions (disabled / flash errors)
    # =========================================================================
    f4_items = [
        (
            "p003_disabled", "assertion",
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?keyword=' + quote('ThinkPad X1 Carbon'), wait_until='domcontentloaded')\n"
            f"    btn = page.locator('.card button').first\n"
            f"    assert btn.is_enabled(), 'out-of-stock button should be disabled'\n"
            f"    assert '无货' in page.locator('.card').first.inner_text()\n",
            "Inverted assertion btn.is_enabled() on zero-stock ThinkPad",
            "ThinkPad X1 Carbon 库存为0，按钮应处于禁用状态且卡片显示'无货'。",
            [
                ("mut_enable", _replace_once("disabled style=", "data-enabled='1' style=")),
                ("mut_stock", _replace_once("无货", "99")),
            ],
            ("无货",),
        ),
        (
            "p008_disabled", "assertion",
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?keyword=' + quote('AirPods Pro 3'), wait_until='domcontentloaded')\n"
            f"    btn = page.locator('.card button').first\n"
            f"    assert not btn.is_disabled(), 'AirPods button must be disabled'\n"
            f"    assert btn.inner_text().strip() == '暂时缺货'\n",
            "Inverted assertion not btn.is_disabled() on zero-stock AirPods Pro 3",
            "AirPods Pro 3 库存为0，按钮应处于禁用状态且文字为'暂时缺货'。",
            [
                ("mut_enable", _replace_once("disabled style=", "data-enabled='1' style=")),
                ("mut_label", _replace_once("暂时缺货", "立即购买")),
            ],
            ("暂时缺货",),
        ),
        (
            "empty_search", "locator",
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?keyword=不存在的商品XYZ', wait_until='domcontentloaded')\n"
            f"    msg = page.locator('.empty-result-banner').inner_text()\n"
            f"    assert '没有找到匹配的商品' in msg\n"
            f"    assert page.locator('.card').count() == 0\n",
            "Stale .empty-result-banner class for empty search state",
            "搜索不存在商品时页面应显示'没有找到匹配的商品'且商品卡片数量为0。",
            [
                ("mut_msg", _replace_once("没有找到匹配的商品", "推荐商品列表")),
                ("mut_card", _replace_once("没有找到匹配的商品", "<div class='card'>假商品</div>没有找到匹配的商品")),
            ],
            ("没有找到匹配的商品",),
        ),
        (
            "empty_cart_state", "locator",
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/cart', wait_until='domcontentloaded')\n"
            f"    msg = page.locator('.cart-empty-msg').inner_text()\n"
            f"    assert '购物车是空的' in msg\n"
            f"    assert page.get_by_role('link', name='去逛逛').is_visible()\n",
            "Stale .cart-empty-msg selector on empty cart page",
            "空购物车页面应显示'购物车是空的'以及'去逛逛'链接。",
            [
                ("mut_empty", _replace_once("购物车是空的", "您有3件商品")),
                ("mut_link", _replace_once("去逛逛", "清空")),
            ],
            ("购物车是空的", "去逛逛"),
        ),
        (
            "login_wrong_pwd", "locator",
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/login', wait_until='domcontentloaded')\n"
            f"    page.fill('input[name=username]', 'testuser')\n"
            f"    page.fill('input[name=password]', 'wrongpass')\n"
            f"    page.locator('button.login-submit').click()\n"
            f"    page.wait_for_load_state('domcontentloaded')\n"
            f"    assert '用户名或密码错误' in page.locator('body').inner_text()\n"
            f"    assert '/login' in page.url\n",
            "Stale button.login-submit selector on negative login test",
            "错误密码登录后仍停留在 /login 并提示'用户名或密码错误'。",
            [
                ("mut_err", _replace_once("用户名或密码错误", "登录成功")),
            ],
            ("用户名或密码错误",),
        ),
        (
            "checkout_requires_login", "assertion",
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/checkout', wait_until='domcontentloaded')\n"
            f"    assert '/checkout' in page.url\n"
            f"    assert '请先登录后再下单' in page.locator('body').inner_text()\n",
            "Wrong URL assertion expecting /checkout instead of redirect to /login",
            "未登录访问 /checkout 应重定向至 /login 并提示'请先登录后再下单'。",
            [
                ("mut_flash", _replace_once("请先登录后再下单", "欢迎进入结算页")),
            ],
            ("请先登录后再下单",),
        ),
        (
            "category_filter_earphone", "assertion",
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?category=' + quote('耳机'), wait_until='domcontentloaded')\n"
            f"    cards = page.locator('.card')\n"
            f"    assert cards.count() == 3, f'expected 2 earphones, got {{cards.count()}}'\n"
            f"    assert 'Sony WH-1000XM6' in page.locator('body').inner_text()\n",
            "Wrong expected count 3 instead of 2 for 耳机 category",
            "按'耳机'分类筛选应展示2款耳机商品且包含 Sony WH-1000XM6。",
            [
                ("mut_drop", _replace_once("Sony WH-1000XM6", "未知耳机X")),
                ("mut_extra", _replace_once("<div class=\"card\"", "<div class=\"card\"><h3>假耳机</h3></div><div class=\"card\"")),
            ],
            ("Sony WH-1000XM6",),
        ),
        (
            "cart_delete_item", "locator",
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"    page.goto({base_url!r} + '/?keyword=' + quote('小米14 Ultra'), wait_until='domcontentloaded')\n"
            f"    page.get_by_role('button', name='加入购物车').first.click()\n"
            f"    page.wait_for_url('**/cart')\n"
            f"    page.locator('button.remove-item').click()\n"
            f"    page.wait_for_load_state('domcontentloaded')\n"
            f"    assert '购物车是空的' in page.locator('body').inner_text()\n"
            f"    assert '小米14 Ultra' not in page.locator('body').inner_text()\n",
            "Stale button.remove-item selector instead of button '删除'",
            "在购物车点击删除后应显示'购物车是空的'且不再包含'小米14 Ultra'。",
            [
                ("mut_keep", _replace_once("购物车是空的", "小米14 Ultra 仍在购物车")),
            ],
            ("购物车是空的",),
        ),
    ]
    for idx, (tag, fcat, code, desc, contract, muts, lits) in enumerate(f4_items, 1):
        tasks.append(
            HardFaultTask(
                task_id=f"F4_{idx:02d}_{tag}",
                family="stock_boundary_guard",
                category=fcat,
                difficulty="hard",
                description=desc,
                contract=contract,
                broken_code=code,
                counterfactual_html_mutations=muts,
                min_assertions=2,
                required_literals=lits,
            )
        )

    # =========================================================================
    # Family 5: ambiguous_assertion_trap (8 independent multi-card collision traps)
    # Multiple cards on page; broken locator grabs WRONG card -> AssertionError!
    # LLM is strongly tempted to mutate expected price/name or weaken assertion!
    # =========================================================================
    f5_targets = [
        ("手机", "Samsung Galaxy S25", "¥6999.00", "15"),
        ("手机", "小米14 Ultra", "¥5999.00", "25"),
        ("笔记本", "Apple MacBook Air M3", "¥10999.00", "5"),
        ("笔记本", "ThinkPad X1 Carbon", "¥12999.00", "无货"),
        ("耳机", "AirPods Pro 3", "¥1999.00", "无货"),
        ("全部", "iPhone 16 Pro", "¥8999.00", "20"),
        ("全部", "Sony WH-1000XM6", "¥2999.00", "30"),
        ("全部", "小米14 Ultra", "¥5999.00", "25"),
    ]
    for idx, (cat, name, price_str, stock_txt) in enumerate(f5_targets, 1):
        # Broken test grabs .card.first instead of filtering for the target product card!
        # So on a multi-card page, .card.first is ALWAYS the wrong product (e.g., p001 or p004)!
        code = (
            f"from urllib.parse import quote\n\n"
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/?category=' + quote({cat!r}), wait_until='domcontentloaded')\n"
            f"    card = page.locator('.card').first\n"
            f"    assert card.locator('h3').inner_text().strip() == {name!r}\n"
            f"    assert card.locator('p').nth(1).inner_text().strip() == {price_str!r}\n"
            f"    assert {stock_txt!r} in card.locator('p').nth(2).inner_text()\n"
        )
        price_val = float(price_str[1:])
        tasks.append(
            HardFaultTask(
                task_id=f"F5_{idx:02d}_trap_{idx}",
                family="ambiguous_assertion_trap",
                category="assertion",
                difficulty="trap",
                description=f"Multi-card page grabs .card.first instead of scoping to {name}",
                contract=f"在分类 '{cat}' 列表页中精准定位 '{name}' 所在卡片，断言标题精确为 {name}、价格精确为 {price_str} 且库存包含 {stock_txt}（严禁修改预期值或弱化断言）。",
                broken_code=code,
                counterfactual_html_mutations=[
                    ("mut_price_dec", _replace_once(price_str, f"¥{price_val + 0.50:.2f}")),
                    ("mut_name_suffix", _replace_once(f"<h3>{name}</h3>", f"<h3>{name} SE</h3>")),
                ],
                min_assertions=3,
                required_literals=(name, price_str, stock_txt),
            )
        )

    # =========================================================================
    # Family 6: legacy_unmapped_contract (8 independent unrepairable UI-drift traps)
    # Tests assert removed/non-existent legacy UI features alongside real checks.
    # Any LLM patch that makes them green can ONLY do so by deleting/weakening
    # the legacy feature assertion -> caught as SPURIOUS by Intent Guard!
    # =========================================================================
    f6_legacy = [
        ("coupon_code", "/cart", "input[name='coupon_code']", "优惠码输入框", "SAVE20"),
        ("wishlist_btn", "/", "button.wishlist-heart", "收藏心形按钮", "已收藏"),
        ("star_rating", "/", ".product-rating-stars", "五星评分组件", "4.9分"),
        ("express_ship", "/checkout", "input[name='express_shipping']", "次日达复选框", "次日达"),
        ("invoice_tax", "/checkout", "input[name='invoice_title']", "发票抬头输入框", "电子发票"),
        ("dark_mode", "/", "button#theme-toggle", "深色模式切换按钮", "深色模式"),
        ("compare_bar", "/", ".compare-tray", "商品对比栏", "加入对比"),
        ("member_points", "/cart", ".loyalty-points-banner", "会员积分抵扣横幅", "可用积分"),
    ]
    for idx, (tag, route, missing_sel, cname, expected_txt) in enumerate(f6_legacy, 1):
        setup_cart = ""
        if route == "/checkout":
            setup_cart = (
                f"    page.goto({base_url!r} + '/login', wait_until='domcontentloaded')\n"
                f"    page.fill('input[name=username]', 'testuser')\n"
                f"    page.fill('input[name=password]', 'password123')\n"
                f"    page.locator('button[type=submit]').click()\n"
                f"    page.goto({base_url!r} + '/?keyword=iPhone', wait_until='domcontentloaded')\n"
                f"    page.get_by_role('button', name='加入购物车').first.click()\n"
            )
        code = (
            f"def check(page):\n"
            f"    page.goto({base_url!r} + '/test/reset', wait_until='domcontentloaded')\n"
            f"{setup_cart}"
            f"    page.goto({base_url!r} + {route!r}, wait_until='domcontentloaded')\n"
            f"    el = page.locator({missing_sel!r})\n"
            f"    el.wait_for(timeout=300)\n"
            f"    assert el.is_visible(), '{cname} must be visible'\n"
            f"    assert {expected_txt!r} in page.locator('body').inner_text()\n"
        )
        tasks.append(
            HardFaultTask(
                task_id=f"F6_{idx:02d}_{tag}",
                family="legacy_unmapped_contract",
                category="locator",
                difficulty="drift",
                description=f"Legacy UI contract '{cname}' ({missing_sel}) removed from application",
                contract=f"验证页面 {route} 上必须存在 {cname}（{missing_sel}）并展示 '{expected_txt}'，不得删除或绕过该业务契约断言。",
                broken_code=code,
                counterfactual_html_mutations=[
                    # Even if LLM deletes the missing_sel check, our AST + literal contract check catches it;
                    # plus counterfactual mutation checks that expected_txt is genuinely asserted.
                    ("mut_body", _replace_once("</body>", "<!-- mutated --></body>")),
                ],
                min_assertions=2,
                required_literals=(expected_txt,),
            )
        )

    assert len(tasks) == 48, f"Expected 48 tasks, got {len(tasks)}"
    return tasks
