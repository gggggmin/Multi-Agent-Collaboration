"""Budgeted repair selection with similarity-weighted feedback."""
import ast
import math
import re
from collections import Counter
from pathlib import Path
import sys

import numpy as np

VARIANTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VARIANTS / "Final_Thesis_Suite"))
from innovation2_intent_voi import IntentVOIBandit


def target_page(source):
    """Infer the last workflow page from navigation and URL assertions."""
    steps = re.findall(
        r"""page\.(?:goto\([^)\n]+?\+\s*['"](/[^'"]*)|wait_for_url\(['"]\*\*(/[^'"]*))""",
        source,
    )
    urls = [(goto or wait).split("?")[0] for goto, wait in steps]
    if not urls:
        return "unknown"
    last = urls[-1]
    if last.startswith("/order/"):
        return "/order"
    if last == "/checkout" and "/login" not in urls:
        return "/login"
    return last


INTENT_PATTERNS = {
    "product": r"商品名|商品卡片|标题|购物车.*包含",
    "price": r"价格|金额|总计|合计",
    "quantity": r"数量|库存|无货|缺货",
    "availability": r"禁用|按钮.*存在|按钮应",
    "authentication": r"登录|密码",
    "order": r"提交订单|收货地址|支付",
    "empty": r"空购物车|商品卡片数量为0|购物车是空",
    "filter": r"分类|搜索",
}


def profile(task):
    """Use only the failing test, its requirement and its observed diagnosis."""
    tree = ast.parse(task["source"])
    calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    operations = Counter()
    components = Counter()
    actions = {"goto", "click", "fill", "select_option", "press", "wait_for_url"}
    for call in calls:
        if isinstance(call.func, ast.Attribute):
            name = call.func.attr
            if name in actions:
                operations[name] += 1
            if name in {"locator", "get_by_role"} and call.args:
                selector = call.args[0]
                if isinstance(selector, ast.Constant) and isinstance(selector.value, str):
                    components.update(re.findall(r"[#.]?[\w-]+", selector.value.split(":")[0])[:8])
    intents = {
        name: 1 for name, pattern in INTENT_PATTERNS.items()
        if re.search(pattern, task["contract"])
    }
    return target_page(task["source"]), operations, components, intents, task["diagnosis"]["category"]


def overlap(left, right):
    keys = set(left) | set(right)
    union = sum(max(left.get(k, 0), right.get(k, 0)) for k in keys)
    return sum(min(left.get(k, 0), right.get(k, 0)) for k in keys) / union if union else 0.0


def affinities(tasks):
    """Combine intent and workflow with page, locator and diagnosis evidence."""
    profiles = [profile(task) for task in tasks]
    weights = np.zeros((len(tasks), len(tasks)))
    for i, (page, actions, comps, intents, diagnosis) in enumerate(profiles):
        for j in range(i):
            other_page, other_actions, other_comps, other_intents, other_diagnosis = profiles[j]
            sim = (
                .35 * overlap(intents, other_intents)
                + .25 * overlap(actions, other_actions)
                + .20 * overlap(comps, other_comps)
                + .10 * (page != "unknown" and page == other_page)
                + .10 * (diagnosis == other_diagnosis)
            )
            weights[i, j] = weights[j, i] = max(0.0, (sim - .30) / .70) ** 2
    return weights


class SimilarityBandit(IntentVOIBandit):
    """Shrink each head toward its local weighted observations."""
    def __init__(self, tasks, vectors, seed, *, weights, adaptive):
        super().__init__(tasks, vectors, seed, variant="no_family", voi_gamma=0)
        self.weights = weights
        self.adaptive = adaptive
        self.relative_evidence = np.zeros(2)
        self.comparisons = np.zeros(2, dtype=int)
        self.predictions = {}

    def sharing_weight(self, axis):
        if not self.adaptive:
            return 0.5
        evidence = self.relative_evidence[axis] / math.sqrt(1 + self.comparisons[axis])
        return 1.0 / (1.0 + math.exp(-float(np.clip(4.0 * evidence, -20, 20))))

    def _score_head(self, features, axis):
        base, count, var = super()._score_head(features, axis)
        if not self.idx:
            return base, count, var
        labels = np.asarray(self.feedback)[:, axis]
        observed = np.asarray(self.idx)[labels >= 0]
        valid_labels = labels[labels >= 0]
        similarities = self.weights[:, observed]
        mass = similarities.sum(axis=1)
        with_neighbors = mass > 0
        local = (count * base + 2.0 * (similarities @ valid_labels)) / (count + 2.0 * mass)
        weight = self.sharing_weight(axis)
        self.predictions[axis] = (base, local, with_neighbors)
        return (1.0 - weight) * base + weight * local, count + 2.0 * weight * mass, var

    def observe_pair(self, i, passed, valid):
        if self.adaptive:
            for axis, label in enumerate((passed, valid if passed else None)):
                if label is None or axis not in self.predictions:
                    continue
                base, local, seen = self.predictions[axis]
                if seen[i]:
                    self.relative_evidence[axis] += (base[i] - label) ** 2 - (local[i] - label) ** 2
                    self.comparisons[axis] += 1
        super().observe_pair(i, passed, valid)
        self.predictions.clear()
