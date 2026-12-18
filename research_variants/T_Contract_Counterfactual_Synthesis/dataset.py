"""Load frozen Q+R real Chromium observations, 47-doc requirement corpus, and holdout faults."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
Q_DIR = VARIANTS / "Q_Three_Approaches"
R_DIR = VARIANTS / "R_Mutation_Confirmation"
M_DIR = VARIANTS / "M_P0"

sys.path.insert(0, str(Q_DIR))
sys.path.insert(0, str(R_DIR))
import mutation as q_mut  # noqa: E402
import methods as r_meth  # noqa: E402

FAMILIES = (
    "increase", "remove", "hit", "miss",
    "price_floor", "clear_filter", "checkout_summary", "invalid_coupon",
)

GOLD_REQUIREMENT = {
    "increase": "增加购物车商品数量",
    "remove": "删除购物车商品",
    "hit": "关键词搜索商品",
    "miss": "搜索不存在的关键词",
    "price_floor": "价格区间筛选",
    "clear_filter": "清除筛选条件",
    "checkout_summary": "游客用户进入结算页",
    "invalid_coupon": "应用无效优惠码",
}

# Brief, realistic user intents without spoiling every acceptance field
BRIEF_TASKS = {
    "increase": (
        "顾客在购物袋里把其中一件货品多加一份。",
        "买家给采购篮里已有的一件商品增加一个购买数量。",
        "购物篮内已有两款货品，顾客给目标货品点一次加号。",
        "在购物袋明细中将目标商品的件数上调一档。",
        "用户准备多买一件篮中已有的目标商品。",
        "顾客在结账前把购物袋某一条目的数量加一。",
    ),
    "remove": (
        "顾客不想买购物袋里的其中一款商品，点击移除。",
        "买家从采购篮中删掉选中的那款货品。",
        "购物篮原本有两款商品，顾客把目标商品撤掉。",
        "用户点击购物袋里目标条目旁的删除按钮。",
        "结账前买家从待购清单里去掉其中一种货品。",
        "顾客在购物袋中取消购买目标商品。",
    ),
    "hit": (
        "顾客在搜索框输入一个已知在售货品的词并提交。",
        "买家通过查找栏搜索店铺里存在的某款商品。",
        "用户在顶部搜索入口键入目标货品名称片段进行查找。",
        "顾客按关键词检索目录中确定录入的商品。",
        "买家输入商品名称中的单词查找对应货品。",
        "用户在商品检索框搜索一款已知存在的货品。",
    ),
    "miss": (
        "顾客在搜索框输入一串库存中不存在的词并提交。",
        "买家提交一个目录里找不到的虚构商品词。",
        "用户在查找栏输入拼错且无对应商品的关键词。",
        "顾客搜索一个商城里从未上架的随机字符串。",
        "买家尝试在目录里检索完全不存在的货品名称。",
        "用户提交无效搜索词查看无匹配时的页面。",
    ),
    "price_floor": (
        "顾客在商品目录设置一个最低价格条件来缩小范围。",
        "买家按价格下限对商品列表做筛选。",
        "用户在目录页输入最低价门槛并查看筛选后的商品。",
        "顾客启用最低价过滤，只看高于该价格的商品。",
        "买家在目录里限定最低售价并刷新列表。",
        "用户设置商品价格下限进行列表过滤。",
        "顾客在商城目录按最低价筛选可见商品。",
        "买家通过最低价格条件过滤商品目录。",
    ),
    "clear_filter": (
        "顾客去掉商品目录里刚刚生效的价格筛选条件。",
        "买家点击清除按钮取消当前的价格过滤。",
        "用户在已筛选的目录页把价格条件清空。",
        "顾客取消价格区间筛选，回到未过滤列表。",
        "买家移除商品列表上的价格筛选标签。",
        "用户清空目录页的价格过滤条件。",
        "顾客重置商品目录的价格筛选设置。",
        "买家关闭当前生效的价格筛选。",
    ),
    "checkout_summary": (
        "游客在购物车放入两款商品后进入结算页查看摘要。",
        "未登录买家从购物袋跳转到结算预览页面。",
        "游客带着两款商品打开订单结算摘要。",
        "未登录用户点击结账进入结算页核对订单信息。",
        "游客把两件不同商品加入购物车并打开结算页。",
        "买家以游客身份进入结算页查看待购摘要。",
        "未登录顾客从购物车进入结算摘要界面。",
        "游客打开包含两款商品的结算预览页。",
    ),
    "invalid_coupon": (
        "游客在结算页输入一个不存在的优惠码并点击应用。",
        "买家在结账界面提交无效的促销代码。",
        "用户在结算页尝试使用一个错误的折扣码。",
        "游客输入虚构优惠码并触发校验。",
        "买家在订单结算页填写过期或不存在的优惠券码。",
        "未登录顾客在结算摘要里提交无效优惠码。",
        "用户在结算页测试输入非法促销码。",
        "游客在结账页面尝试应用一个找不到的优惠码。",
    ),
}

# Field descriptions for each workflow's page DOM schema
FIELDS_DESC = {
    "increase": {
        "target_qty": "目标商品当前数量（整数）",
        "other_qty": "另一未操作商品当前数量（整数）",
        "target_present": "目标商品是否在购物车可见（布尔）",
        "other_present": "另一未操作商品是否在购物车可见（布尔）",
        "subtotal": "购物车商品小计（美分，整数）",
        "total": "购物车订单总价（美分，整数）",
    },
    "remove": {
        "target_qty": "目标商品当前数量（整数）",
        "other_qty": "另一保留商品当前数量（整数）",
        "target_present": "目标商品是否仍存在于购物车（布尔）",
        "other_present": "另一保留商品是否仍存在于购物车（布尔）",
        "subtotal": "购物车商品小计（美分，整数）",
        "total": "购物车订单总价（美分，整数）",
    },
    "hit": {
        "result_count": "搜索结果条目总数（整数）",
        "target_found": "目标商品是否出现在结果列表中（布尔）",
        "target_link": "目标商品卡片的链接路径（字符串）",
        "target_price": "目标商品卡片是否正常显示价格（布尔）",
        "empty_message": "页面是否显示无匹配结果提示（布尔）",
        "unrelated_count": "结果中与关键词无关的商品数（整数）",
    },
    "miss": {
        "result_count": "搜索结果条目总数（整数）",
        "target_found": "目标商品是否出现在结果列表中（布尔）",
        "target_link": "目标商品卡片的链接路径（字符串）",
        "target_price": "目标商品卡片是否正常显示价格（布尔）",
        "empty_message": "页面是否显示无匹配结果提示（布尔）",
        "unrelated_count": "结果中与关键词无关的商品数（整数）",
    },
    "price_floor": r_meth.FIELDS["price_floor"],
    "clear_filter": r_meth.FIELDS["clear_filter"],
    "checkout_summary": r_meth.FIELDS["checkout_summary"],
    "invalid_coupon": r_meth.FIELDS["invalid_coupon"],
}

REFS_DESC = {
    "increase": {
        "prior_target_qty": "操作前目标商品件数",
        "prior_other_qty": "操作前另一商品件数",
        "unchanged_total": "操作前购物车总价（美分）",
        "incremented_target_qty": "目标商品原件数加一",
        "increase_total": "目标加购一件后的理论总价（美分）",
        "remaining_other_total": "另一商品单价乘原件数（美分）",
        "target_unit_cents": "目标商品单价（美分）",
    },
    "remove": {
        "prior_target_qty": "操作前目标商品件数",
        "prior_other_qty": "操作前另一商品件数",
        "unchanged_total": "操作前购物车总价（美分）",
        "incremented_target_qty": "目标商品原件数加一",
        "increase_total": "目标加购一件后的理论总价（美分）",
        "remaining_other_total": "仅保留另一商品时的理论总价（美分）",
        "target_unit_cents": "目标商品单价（美分）",
    },
    "hit": {"target_path": "目标商品在目录中的标准链接路径"},
    "miss": {"target_path": "目录中某个参考商品的链接路径"},
    "price_floor": r_meth.REFERENCES["price_floor"],
    "clear_filter": r_meth.REFERENCES["clear_filter"],
    "checkout_summary": r_meth.REFERENCES["checkout_summary"],
    "invalid_coupon": r_meth.REFERENCES["invalid_coupon"],
}

PREDICATES = ("eq", "ne", "gt", "ge", "lt", "le")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_corpus():
    raw = read_json(M_DIR / "drafts.json")
    corpus = []
    for group in raw:
        for row in group["requirements"]:
            corpus.append(dict(
                id=f"R{len(corpus) + 1:02d}",
                name=row["name"],
                body="\n".join(row[k] for k in ("name", "pre", "step", "expected")),
            ))
    assert len(corpus) == 47
    return corpus


def load_records():
    """Return dict[family] -> {'dev': [...], 'holdout': [...]} with unified format."""
    by_family = {fam: {"dev": [], "holdout": []} for fam in FAMILIES}
    # Load Q observations (24 files)
    for path in sorted((Q_DIR / "observations").glob("*.json")):
        rec = read_json(path)
        job = rec["job"]
        fam = job["family"]
        split = "dev" if job["split"] == "development" else "holdout"
        refs = q_mut.environment(rec)
        holdout_mutants = q_mut.mutants(rec, development=(split == "dev"))
        by_family[fam][split].append(dict(
            id=job["id"],
            source="Q",
            family=fam,
            index=job["index"],
            split=split,
            task=BRIEF_TASKS[fam][job["index"]],
            control=rec["after"],
            refs=refs,
            mutants=holdout_mutants,
        ))
    # Load R observations (32 files, excluding price_filter anomaly archive)
    for fam in ("price_floor", "clear_filter", "checkout_summary", "invalid_coupon"):
        for path in sorted((R_DIR / "observations").glob(f"{fam}_*.json")):
            rec = read_json(path)
            job = rec["job"]
            split = "dev" if job["split"] == "development" else "holdout"
            holdout_mutants = r_meth.mutants(rec, development=(split == "dev"))
            by_family[fam][split].append(dict(
                id=job["id"],
                source="R",
                family=fam,
                index=job["index"],
                split=split,
                task=BRIEF_TASKS[fam][job["index"]],
                control=rec["after"],
                refs=rec["refs"],
                mutants=holdout_mutants,
            ))
    for fam in FAMILIES:
        by_family[fam]["dev"].sort(key=lambda r: r["index"])
        by_family[fam]["holdout"].sort(key=lambda r: r["index"])
        assert len(by_family[fam]["dev"]) == 2, (fam, len(by_family[fam]["dev"]))
    total_holdout = sum(len(v["holdout"]) for v in by_family.values())
    total_faults = sum(len(r["mutants"]) for v in by_family.values() for r in v["holdout"])
    assert total_holdout == 40, total_holdout
    assert total_faults == 162, total_faults
    return by_family


def check_passes(check, obs, refs):
    field = check["field"]
    if field not in obs:
        return False
    actual = obs[field]
    expected = refs[check["ref"]] if "ref" in check else check["value"]
    op = check["op"]
    if op == "eq":
        return type(actual) is type(expected) and actual == expected
    if op == "ne":
        return type(actual) is type(expected) and actual != expected
    if type(actual) is not int or type(expected) is not int:
        return False
    if op == "gt":
        return actual > expected
    if op == "ge":
        return actual >= expected
    if op == "lt":
        return actual < expected
    if op == "le":
        return actual <= expected
    return False


def suite_passes(checks, obs, refs):
    return bool(checks) and all(check_passes(ck, obs, refs) for ck in checks)


def evaluate_record(checks, record):
    clean = suite_passes(checks, record["control"], record["refs"])
    if not clean:
        return dict(clean=False, detected=[], total=len(record["mutants"]))
    detected = [
        name for name, mut_obs in record["mutants"].items()
        if not suite_passes(checks, mut_obs, record["refs"])
    ]
    return dict(clean=True, detected=detected, total=len(record["mutants"]))


def normalize_checks(obj, family, max_items=12):
    raw = obj.get("checks") if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        return []
    allowed_fields = FIELDS_DESC[family]
    allowed_refs = REFS_DESC[family]
    out = []
    for item in raw[:max_items]:
        if not isinstance(item, dict):
            continue
        field = item.get("field")
        op = item.get("op")
        if field not in allowed_fields or op not in PREDICATES:
            continue
        ref = item.get("ref")
        if isinstance(ref, str) and ref in allowed_refs:
            ck = dict(field=field, op=op, ref=ref)
        elif "value" in item and type(item["value"]) in (int, bool, str):
            val = item["value"]
            if op not in ("eq", "ne") and type(val) is not int:
                continue
            ck = dict(field=field, op=op, value=val)
        else:
            continue
        if ck not in out:
            out.append(ck)
    return out


def prior_manifest():
    return {
        f.relative_to(VARIANTS).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(VARIANTS.rglob("*"))
        if f.is_file() and HERE not in f.parents and "__pycache__" not in f.parts
    }
