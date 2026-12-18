"""Decoupled external business-invariant oracle for Z2_PPO_Attribution_Audit.

Inspects ONLY public HTTP transition tuples (prev_snap, action_name, next_snap, status_code)
and NEVER reads sut_app's internal `bugs` field.
"""


class ExternalBusinessOracle:
    """Tracks session/store state externally across an episode to verify general business invariants."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.cancelled_limited_qty = 0
        self.prev_order_status = {}
        self.max_stock_limited = 2

    def check(self, prev_snap, action_name, next_snap, status_code):
        """Return list of externally detected business invariant violations."""
        found = []
        if status_code >= 500:
            found.append("BUG_08_CHECKOUT_EMPTY_ADDRESS_EXPRESS_CRASH")
            return found

        sub = next_snap.get("subtotal", 0)
        coupon = next_snap.get("coupon", "")
        role = next_snap.get("role", "guest")
        total = next_snap.get("total", 0)
        page = next_snap.get("page", "")
        ship_m = next_snap.get("shipping_method", "standard")
        ship_c = next_snap.get("shipping_cost", 15)

        # Invariant 1: Threshold coupon SAVE50 requires subtotal >= 500
        if coupon == "SAVE50" and 0 < sub < 500:
            found.append("BUG_01_DISCOUNT_RETAINED_BELOW_THRESHOLD")

        # Invariant 2: Payable total must never be negative
        if total < 0:
            found.append("BUG_02_NEGATIVE_TOTAL_COUPON_STACK")

        # Invariant 4: VIP-only coupon must not remain active for non-VIP role
        if coupon == "VIP20" and role != "vip":
            found.append("BUG_04_VIP_DISCOUNT_LEAKS_AFTER_LOGOUT")

        # Invariant 5: Checkout express shipping cost must match express rate (35)
        if page == "checkout" and ship_m == "express" and ship_c != 35:
            found.append("BUG_05_EXPRESS_SHIPPING_LOST_ON_COUPON_UPDATE")

        # Invariant 10: Logging in must preserve guest cart quantities
        if action_name in ("login_user", "login_vip") and prev_snap is not None:
            old_cart = prev_snap.get("cart", {})
            new_cart = next_snap.get("cart", {})
            if any(new_cart.get(pid, 0) < qty for pid, qty in old_cart.items()):
                found.append("BUG_10_GUEST_CART_MERGE_CLOBBERS_QTY")

        # Track order status transitions externally
        orders = next_snap.get("orders", [])
        for o in orders:
            oid = o["id"]
            prev_st = self.prev_order_status.get(oid)
            cur_st = o["status"]
            # Invariant 6: Refunded amount must never exceed order total
            if o.get("refunded", 0) > o.get("total", 0):
                found.append("BUG_06_DOUBLE_REFUND_OVERFLOW")
            # Invariant 9: Refunded order must not transition to cancelled
            if prev_st == "refunded" and cur_st == "cancelled":
                found.append("BUG_09_CANCEL_ALREADY_REFUNDED_ORDER")
            if prev_st == "paid" and cur_st == "cancelled":
                self.cancelled_limited_qty += o.get("items", {}).get("p_limited", 0)
            self.prev_order_status[oid] = cur_st

        # Invariant 3: Stock conservation after cancellation
        if action_name == "add_limited" and next_snap.get("flash") == "out_of_stock":
            if self.cancelled_limited_qty > 0 and next_snap.get("stock_limited", 2) < self.max_stock_limited:
                found.append("BUG_03_CANCEL_STOCK_LEAK")

        # Invariant 7: Reorder must not add quantity exceeding available stock
        if action_name == "order_reorder" and prev_snap is not None:
            prev_stock = prev_snap.get("stock_limited", 2)
            prev_qty = prev_snap.get("cart", {}).get("p_limited", 0)
            new_qty = next_snap.get("cart", {}).get("p_limited", 0)
            if (new_qty - prev_qty) > prev_stock:
                found.append("BUG_07_REORDER_BYPASSES_STOCK_LIMIT")

        return sorted(set(found))
