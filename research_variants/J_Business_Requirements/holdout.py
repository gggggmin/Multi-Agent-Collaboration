"""Independent cases and expected business truth, withheld from the gate."""
from decimal import Decimal

from business_gate import Requirement, fixture, product
from field_gate import currency_value


def heldout_cases(spec):
    def make(*rows, **kwargs):
        return fixture(*rows, layout="reordered", **kwargs)

    if spec.kind == "login":
        return [
            make(name="redirect_query_parameters", path="/login?lang=zh", error=spec.notice, expected=True),
            make(name="login_in_next_parameter_only", path="/?next=/login", error=spec.notice, expected=False),
            make(name="unrelated_form_failure", path="/login", error="验证码错误", expected=False),
            make(name="cached_message_in_sidebar", path="/login", aside=spec.notice,
                 error="会话已过期", expected=False),
        ]
    if spec.kind == "empty_search":
        return [
            make(name="empty_with_tip", notice=spec.notice, aside="尝试其他关键词", expected=True),
            make(name="tooltip_repeats_empty_message", aside=spec.notice, expected=False),
            make(product(spec.notice), name="result_with_empty_message_in_title",
                 notice=spec.notice, expected=False),
        ]
    if spec.kind == "category":
        name = spec.item
        cat = spec.category
        other = product("另一个筛选结果", cat)
        return [
            make(other, product(name, cat), name="permuted_results", expected=True),
            make(other, product("活动推荐", cat), name="name_only_in_recommendation", aside=name, expected=False),
            make(product(name, cat), product("混入其他类目", "配件"), name="category_contamination", expected=False),
            make(product(name, cat), product(name, cat), name="duplicate_result", expected=False),
        ]
    if spec.kind == "availability":
        sold_out = product(spec.item, stock="无货", button="disabled")
        return [
            make(sold_out, name="real_disabled_control", keyword=spec.item, aside="可收藏到心愿单", expected=True),
            make(dict(sold_out, label="加入购物车", button="enabled", stock="99"),
                 name="available_instead_of_unavailable", keyword=spec.item, expected=False),
            make(dict(sold_out, button="missing"), name="purchase_control_removed", keyword=spec.item, expected=False),
            make(dict(sold_out, label="加入购物车"), name="different_purchase_label",
                 keyword=spec.item, expected=not spec.notice),
            make(product("另一款缺货商品", stock="无货", button="disabled"),
                 name="other_product_is_unavailable", keyword=spec.item, expected=False),
        ]
    cat = spec.category if spec.category and spec.category != "全部" else "手机"
    stock = ("无货" if spec.stock == 0 else str(spec.stock)) if spec.kind == "product_stock" else "9"
    genuine = product(spec.item, cat, spec.price, stock)
    changed = f"¥{currency_value(spec.price) - Decimal('.07'):.2f}"
    cases = [
        make(genuine, name="exact_result_with_sidebar", aside="猜你想看", expected=True),
        make(dict(genuine, name="新版 " + spec.item), name="wrong_product_name", expected=False),
        make(dict(genuine, price=changed), name="price_below_expected", aside=spec.price, expected=False),
        make(dict(genuine, price=spec.price + " 预估"), name="expected_number_in_untyped_price",
             expected=False),
    ]
    if spec.kind == "product_stock":
        cases.append(
            make(dict(genuine, stock="40" + stock if spec.stock else "2"),
                 name="inventory_decoy", aside=f"历史库存 {stock}", expected=False)
        )
    return cases


def positive_and_negative_controls():
    for i in range(8):
        name = f"独立商品 {i + 1}"
        amount = Decimal("2150.28") + Decimal("75.17") * i
        configurations = (
            Requirement("product", item=name, price=f"¥{amount:.2f}"),
            Requirement("product_stock", item=name, category="电子商品", price=f"¥{amount:.2f}", stock=16 + i),
            Requirement("availability", item=name, notice="暂时缺货"),
            Requirement("empty_search", notice=f"关键词 {i + 10} 没有匹配结果"),
            Requirement("login", notice=f"登录验证失败，提示编号 AUTH-{i + 11}"),
            Requirement("category", item=name, category=f"独立类目 {i + 1}", count=2),
        )
        for spec in configurations:
            for case in heldout_cases(spec):
                yield spec, case
