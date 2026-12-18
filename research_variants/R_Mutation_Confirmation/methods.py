"""Frozen assertion selection and business-observation mutations."""
LIMIT = 3
REQUIREMENTS = {
    "price_floor": (
        "最低价筛选", "商品目录存在多个价位的商品", "在目录设置最低价并查看筛选结果",
        "筛选条件应可见。结果非空时每件商品的页面价格都不能低于设定下限。本次测试输入有已知符合的商品。",
        "页面显示价格筛选标记。",
    ),
    "clear_filter": (
        "清除价格筛选条件", "目录已启用价格区间筛选", "清除价格筛选",
        "价格筛选标记消失。同一目录的首屏恢复筛选前的商品和价格，无缺失、额外商品或价格变化。",
        "筛选标记消失。",
    ),
    "checkout_summary": (
        "游客结算摘要", "未登录购物车包含两款商品，各一件，无优惠、税与运费",
        "从购物车进入结算页，查看订单摘要",
        "摘要包含两款购物车商品。目标商品数量为一、行金额等于目标单价，小计和合计等于两件商品单价之和。",
        "在结算摘要中可以看到目标商品。",
    ),
    "invalid_coupon": (
        "拒绝无效优惠码", "游客结算页中有两款商品，无优惠，已知优惠码不存在",
        "输入该优惠码并尝试应用",
        "显示优惠码无效，输入框呈现错误状态。优惠码未被应用，无优惠行，小计和结算合计保持不变。",
        "显示优惠码无效提示。",
    ),
}
FIELDS = {
    "price_floor": dict(price_chip="价格筛选标记是否出现", below_min="低于输入下限的商品数",
                        result_count="可见商品数", min_price="最低可见商品价（美分）"),
    "clear_filter": dict(price_chip="价格筛选标记是否出现", result_count="当前可见商品数",
                         missing_original="初始首屏中缺失的商品数", unexpected_items="首屏新出现的商品数",
                         prices_changed="同一商品价格改变的数量"),
    "checkout_summary": dict(target_present="目标商品是否存在", other_present="另一商品是否存在",
                              target_qty="目标商品件数", target_line_cents="目标商品行金额（美分）",
                              subtotal_cents="商品小计（美分）", total_cents="订单合计（美分）"),
    "invalid_coupon": dict(error_shown="无效优惠码提示是否可见", invalid_control="输入是否标记为错误",
                           applied_code="优惠码是否显示为已应用", discount_shown="优惠行是否可见",
                           subtotal_cents="商品小计（美分）", total_cents="订单合计（美分）"),
}
REFERENCES = {
    "price_floor": dict(min_allowed="输入的价格下限（美分）"),
    "clear_filter": dict(original_count="筛选前首屏商品数"),
    "checkout_summary": dict(target_unit_cents="目标商品单价（美分）", expected_qty="目标商品加入件数",
                              expected_subtotal="按购物车已知商品单价与件数计算的总值（美分）"),
    "invalid_coupon": dict(expected_subtotal="按购物车已知商品单价与件数计算的小计（美分）",
                           unchanged_total="尝试优惠码之前显示的订单合计（美分）"),
}


def mutants(row, development):
    family = row["job"]["family"]
    actual = row["after"]
    refs = row["refs"]
    if family == "price_floor":
        values = (
            dict(filter_not_visible=dict(price_chip=False),
                 filter_allows_low_price=dict(below_min=2, min_price=refs["min_allowed"]-200))
            if development else
            dict(empty_with_active_filter=dict(result_count=0, min_price=0),
                 one_below_boundary=dict(below_min=1, min_price=refs["min_allowed"]-1),
                 missing_filter_indicator=dict(price_chip=False))
        )
    elif family == "clear_filter":
        values = (
            dict(unchanged_after_clear=dict(price_chip=True, missing_original=2,
                                            result_count=actual["result_count"]-2),
                 stale_marker=dict(price_chip=True))
            if development else
            dict(same_count_wrong_products=dict(missing_original=1, unexpected_items=1),
                 restored_products_wrong_price=dict(prices_changed=2),
                 silently_retains_filter=dict(missing_original=2, result_count=actual["result_count"]-2),
                 stale_marker_after_results_restore=dict(price_chip=True))
        )
    elif family == "checkout_summary":
        values = (
            dict(missing_target_row=dict(target_present=False, target_qty=0, target_line_cents=0),
                 stale_summary_amounts=dict(subtotal_cents=actual["subtotal_cents"]+1600,
                                            total_cents=actual["total_cents"]+1600))
            if development else
            dict(missing_companion=dict(other_present=False),
                 wrong_qty_badge=dict(target_qty=actual["target_qty"]+1),
                 other_line_used_for_target=dict(target_line_cents=actual["target_line_cents"]+1700),
                 double_charged_total=dict(total_cents=actual["total_cents"]+actual["target_line_cents"]),
                 stale_subtotal_only=dict(subtotal_cents=actual["subtotal_cents"]-100))
        )
    else:
        values = (
            dict(no_validation_signal=dict(error_shown=False, invalid_control=False),
                 accepted_invalid_discount=dict(error_shown=False, invalid_control=False, applied_code=True,
                                                discount_shown=True, total_cents=actual["total_cents"]-200))
            if development else
            dict(error_displayed_but_total_changes=dict(total_cents=actual["total_cents"]-500),
                 applied_chip_without_discount=dict(applied_code=True),
                 visual_discount_without_application=dict(discount_shown=True),
                 missing_visible_error_only=dict(error_shown=False),
                 subtotal_drifts=dict(subtotal_cents=actual["subtotal_cents"]+300))
        )
    return {name: actual | changes for name, changes in values.items()}


def normalize(obj, family):
    candidates = obj.get("checks") if isinstance(obj, dict) else None
    out = []
    for item in candidates[:12] if isinstance(candidates, list) else ():
        if not isinstance(item, dict):
            continue
        field, op = item.get("field"), item.get("op")
        if not isinstance(field, str) or field not in FIELDS[family] or op not in ("eq", "ge", "gt", "lt", "le"):
            continue
        reference = item.get("ref")
        if isinstance(reference, str) and reference in REFERENCES[family]:
            check = dict(field=field, op=op, ref=reference)
        elif type(item.get("value")) in (int, bool):
            check = dict(field=field, op=op, value=item["value"])
        else:
            continue
        if check not in out:
            out.append(check)
    return out


def holds(check, observations, refs):
    actual = observations[check["field"]]
    wanted = refs[check["ref"]] if "ref" in check else check["value"]
    if type(actual) is not type(wanted):
        return False
    if check["op"] == "eq":
        return actual == wanted
    return type(actual) is int and dict(ge=actual >= wanted, gt=actual > wanted,
                                        lt=actual < wanted, le=actual <= wanted)[check["op"]]


def evaluate(checks, row, development):
    clean = bool(checks) and all(holds(check, row["after"], row["refs"]) for check in checks)
    cases = mutants(row, development)
    can_detect = [name for name, probe in cases.items() if clean and
                  any(not holds(check, probe, row["refs"]) for check in checks)]
    return dict(clean=clean, mutants=list(cases), detected=can_detect)


def matrix(candidates, dev_rows):
    evaluated = [(check, [evaluate([check], row, True) for row in dev_rows]) for check in candidates]
    good = [(check, {(i, name) for i, result in enumerate(results) for name in result["detected"]})
            for check, results in evaluated if all(result["clean"] for result in results)]
    return [check for check, _ in good], [coverage for _, coverage in good]


def select(pool, coverage, diverse):
    chosen, detected = [], set()
    while len(chosen) < LIMIT:
        options = [i for i in range(len(pool)) if i not in chosen]
        if not options:
            break
        index = max(options, key=lambda i: (len(coverage[i] - detected), -i))
        if chosen and not coverage[index] - detected:
            break
        chosen.append(index)
        detected |= coverage[index]
    if diverse:
        fields = {pool[i]["field"] for i in chosen}
        for i, check in enumerate(pool):
            if len(chosen) == LIMIT:
                break
            if check["field"] not in fields:
                fields.add(check["field"])
                chosen.append(i)
    return [pool[i] for i in chosen]
