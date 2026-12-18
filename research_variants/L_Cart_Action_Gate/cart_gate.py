"""Validate a cart removal against trusted actions, persisted state and visible lines."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CartAction:
    kind: str
    product: str | None


def action_for(request, remove_routes):
    """Project a known application's recorded POST into a business action."""
    path = request["path"]
    payload = request["data"]
    products = payload.get("product_id", [])
    product = products[0] if len(products) == 1 else None
    if path in remove_routes and product is not None:
        return CartAction("remove", product)
    if path == "/cart/update" and len(payload.get("action", [])) == 1:
        return CartAction(payload["action"][0], product)
    return CartAction("other_mutation", product)


def verify_removal(target, before, actions, after, visible):
    """Return a stable rejection reason or 'passed'."""
    if target not in before or before[target] <= 0:
        return "target_missing_in_setup"
    if actions != [CartAction("remove", target)]:
        return "wrong_operation"
    expected = {key: value for key, value in before.items() if key != target}
    if after != expected:
        return "wrong_persisted_cart"
    if sorted(visible) != sorted(expected):
        return "wrong_visible_cart"
    return "passed"
