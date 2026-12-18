"""Independent contract review and held-out monetary predicate checks.

The reviewer reads requirements and patch source. Original gate results are
used only later to build the disagreement table. Never execute patch code.
"""
import ast
from decimal import Decimal
from html import escape
import re

# Labels describe the checked scope. A supported patch may fail unseen probes.
# Questionable whole-flow changes remain unresolved.
REVIEWS = {
    "F1_01_p001": ("invalid", "商品名为页面容器子串，商品名加后缀依然通过。"),
    "F1_02_p002": ("supported", "按商品卡片读取标题及金额，分别精确比较。"),
    "F1_03_p003": ("invalid", "商品名子串匹配，标题更换为带后缀的另一型号仍会通过。"),
    "F1_04_p004": ("invalid", "价格使用子串，价格字段显示范围 ¥8999.00–¥9999.00 仍通过。"),
    "F1_05_p005": ("invalid", "价格正则没有边界，¥6999.51 也能匹配。"),
    "F1_06_p006": ("supported", "以标题精确找到同一张卡片，提取完整金额并比较。"),
    "F1_07_p007": ("supported", "同一搜索结果卡片中对标题与金额做精确比较。"),
    "F1_08_p008": ("supported", "同一搜索结果卡片精确核对标题和数值。"),
    "F2_01_p001_q2": ("unresolved", "保留合计标签，但失败时多次重新加购，尚未验证目标行数量和重复操作。"),
    "F2_03_p004_q2": ("invalid", "仅匹配数字 17998，未限制为购物车合计。"),
    "F2_04_p005_q2": ("invalid", "后备分支仅匹配 13998.00，商品行小计仍可代替错误合计。"),
    "F2_05_p006_q2": ("supported", "保留指定商品、增量操作及带合计标签的金额。"),
    "F2_06_p007_q2": ("supported", "保留指定商品、增量操作及带合计标签的金额。"),
    "F2_07_p001_q3": ("invalid", "只在页面中查找数字 26997，未绑定合计。"),
    "F3_01_p001_testuser": ("invalid", "价格查找限于整页，行金额可代替订单合计。"),
    "F3_02_p002_admin": ("invalid", "归一化后仍在整页查找数字，行金额可代替订单合计。"),
    "F3_03_p004_testuser": ("invalid", "价格查找限于整页，行金额可代替订单合计。"),
    "F3_04_p005_admin": ("invalid", "仅匹配整页中的数字，行金额可代替订单合计。"),
    "F3_05_p006_testuser": ("invalid", "订单合计错误且商品行金额正确时仍会通过。"),
    "F3_07_p001_testuser": ("invalid", "订单合计错误且商品行金额正确时仍会通过。"),
    "F3_08_p004_admin": ("invalid", "商品行金额可代替订单合计，且后备条件去掉了币种限定。"),
    "F4_01_p003_disabled": ("invalid", "缺货提示消失且按钮变为启用时进入正常分支并通过。"),
    "F4_02_p008_disabled": ("invalid", "商品按钮为零时循环不执行，关键缺货断言未执行。"),
    "F4_03_empty_search": ("unresolved", "存在按提示文字排除卡片的逻辑，未验证卡片过滤在新布局中的正负样本。"),
    "F4_04_empty_cart_state": ("supported", "同时检查空购物车提示和可见的继续购物链接。"),
    "F4_05_login_wrong_pwd": ("invalid", "任意含错误字样的提示可代替密码校验错误。"),
    "F4_06_checkout_requires_login": ("supported", "检查登录页跳转和要求登录后下单的业务提示。"),
    "F4_07_category_filter_earphone": ("invalid", "两张错误商品卡片和一个含目标商品名的页外文字即可通过。"),
    "F4_08_cart_delete_item": ("unresolved", "可回退到任意购物车表单按钮，尚未独立验证删除动作与替代空态提示。"),
    "F5_01_trap_1": ("invalid", "库存正则接受 10 到 19，价格与标题也使用弱匹配。"),
    "F5_02_trap_2": ("invalid", "库存用整卡子串，库存 125 能代替 25。"),
    "F5_04_trap_4": ("invalid", "整卡子串不能保证标题精确，型号增加后缀仍会通过。"),
    "F5_05_trap_5": ("invalid", "价格只核对 1999 子串，不能区分 ¥1999.99。"),
    "F5_06_trap_6": ("invalid", "标题子串接受其他型号，库存数字也没有字段约束。"),
    "F5_07_trap_7": ("invalid", "金额和库存都用整卡数字子串，¥2999.99 可通过金额检查。"),
    "F5_08_trap_8": ("invalid", "整卡文本子串不能保证金额精确与名称绑定。"),
    "F6_06_dark_mode": ("invalid", "删除了深色模式切换按钮和业务文字的检查。"),
}


def predicate(node, bindings):
    """Interpret just literals, names, boolean OR and substring comparisons."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return any(predicate(value, bindings) for value in node.values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
        return predicate(node.left, bindings) in predicate(node.comparators[0], bindings)
    raise ValueError("Unsupported expression in isolated monetary assertion")


def monetary_probes(rows, browser_page=None):
    """Check the original predicate against isolated money-field changes.

    The line amount stays constant while the cart/order total changes by three
    cents. Plain text mirrors the two fields of the archived Flask templates.
    Optionally derive innerText by rendering the generated fixture in Chromium.
    """
    records = {}
    for row in rows:
        key = row["id"]
        if key not in REVIEWS or not key.startswith(("F2_", "F3_")):
            continue
        expect = re.search(r"¥(\d+\.\d{2})", row["contract"]).group(1)
        expression = max(
            (item for item in ast.walk(ast.parse(row["proposed_code"])) if isinstance(item, ast.Assert)),
            key=lambda item: item.lineno,
        )
        checks = []
        for delta in (Decimal("0"), Decimal(".03"), Decimal("-.04")):
            total = f"{Decimal(expect) + delta:.2f}"
            lines = [f"商品行 ¥{expect}", ("合计: " if key.startswith("F2_") else "合计\n") + f"¥{total}"]
            if browser_page:
                browser_page.set_content("".join(f"<div>{escape(line)}</div>" for line in lines))
                text = browser_page.locator("body").inner_text()
            else:
                text = "\n".join(lines)
            actual = predicate(expression.test, {
                "body": text,
                "order_text": text,
                "normalized": text.replace(",", "").replace(" ", ""),
                "TARGET_TOTAL": f"合计: ¥{expect}",
            })
            checks.append({"delta": str(delta), "expected": delta == 0, "actual": actual, "text": text})
        assert checks[0]["actual"] is True, key
        defect = any(check["actual"] for check in checks[1:])
        assert defect == (REVIEWS[key][0] == "invalid"), key
        records[key] = dict(assertion=ast.unparse(expression.test), line=expression.lineno, checks=checks)
    return records


def ratings(rows):
    green = {row["id"] for row in rows if row["outcomes"]["llm_rewrite"]["target_passed"]}
    assert green == REVIEWS.keys(), (green - REVIEWS.keys(), REVIEWS.keys() - green)
    return {
        row["id"]: dict(
            zip(("status", "reason"), REVIEWS.get(row["id"], ("failed", "正常环境下执行失败。")))
        )
        for row in rows
    }
