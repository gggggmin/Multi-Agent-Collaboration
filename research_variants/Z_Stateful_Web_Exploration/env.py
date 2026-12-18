"""Stateful Web exploration environment wrapping sut_app.py with sys.monitoring line coverage."""
from pathlib import Path
import sys
import numpy as np

from sut_app import create_sut

SUT_FILE = str((Path(__file__).resolve().parent / "sut_app.py").resolve()).lower()

PAGES = ("home", "help", "product", "login", "cart", "checkout", "orders", "error")
ROLES = ("guest", "regular", "vip")
COUPONS = ("", "SAVE50", "VIP20")
SHIPPING = ("standard", "express")
ORDER_STATUSES = ("none", "paid", "cancelled", "refunded")

# 32 realistic Web UI actions across the storefront
ACTIONS = [
    # Global navigation & shallow catalog/UI distractors (0..13)
    ("nav_home", "GET", "/", {}),
    ("nav_help", "GET", "/help", {}),
    ("nav_login", "GET", "/login", {}),
    ("nav_cart", "GET", "/cart", {}),
    ("nav_orders", "GET", "/orders", {}),
    ("filter_elec", "GET", "/?cat=electronics", {}),
    ("filter_home", "GET", "/?cat=home", {}),
    ("filter_books", "GET", "/?cat=books", {}),
    ("sort_asc", "GET", "/?sort=asc", {}),
    ("sort_desc", "GET", "/?sort=desc", {}),
    ("search_laptop", "GET", "/?q=laptop", {}),
    ("search_none", "GET", "/?q=zzz", {}),
    ("view_laptop", "GET", "/product/p_laptop", {}),
    ("view_limited", "GET", "/product/p_limited", {}),
    # Auth actions (14..17)
    ("login_user", "POST", "/login", {"username": "user", "password": "pw"}),
    ("login_vip", "POST", "/login", {"username": "vip", "password": "pw"}),
    ("login_bad", "POST", "/login", {"username": "user", "password": "wrong"}),
    ("logout", "POST", "/logout", {}),
    # Add-to-cart actions (18..21)
    ("add_laptop", "POST", "/cart/add", {"product_id": "p_laptop"}),
    ("add_mouse", "POST", "/cart/add", {"product_id": "p_mouse"}),
    ("add_mug", "POST", "/cart/add", {"product_id": "p_mug"}),
    ("add_limited", "POST", "/cart/add", {"product_id": "p_limited"}),
    # Cart mutation & coupon actions (22..27)
    ("dec_laptop", "POST", "/cart/update", {"product_id": "p_laptop", "op": "dec"}),
    ("del_laptop", "POST", "/cart/update", {"product_id": "p_laptop", "op": "del"}),
    ("inc_limited", "POST", "/cart/update", {"product_id": "p_limited", "op": "inc"}),
    ("coupon_save50", "POST", "/cart/coupon", {"code": "SAVE50"}),
    ("coupon_vip20", "POST", "/cart/coupon", {"code": "VIP20"}),
    ("coupon_invalid", "POST", "/cart/coupon", {"code": "BADCODE"}),
    # Checkout & Order lifecycle actions (28..35)
    ("go_checkout", "GET", "/checkout", {}),
    ("set_addr_valid", "POST", "/checkout", {"action": "set_address", "address": "123 Main St"}),
    ("set_addr_empty", "POST", "/checkout", {"action": "set_address", "address": ""}),
    ("ship_standard", "POST", "/checkout", {"action": "set_shipping", "method": "standard"}),
    ("ship_express", "POST", "/checkout", {"action": "set_shipping", "method": "express"}),
    ("submit_order", "POST", "/checkout", {"action": "submit"}),
    ("order_cancel", "POST", "/orders", {"op": "cancel"}),
    ("order_refund", "POST", "/orders", {"op": "refund"}),
    ("order_reorder", "POST", "/orders", {"op": "reorder"}),
]
N_ACTIONS = len(ACTIONS)
ACTION_IDX = {name: i for i, (name, _, _, _) in enumerate(ACTIONS)}


class LineCoverageTracker:
    """Zero-dependency exact executed line coverage tracker for sut_app.py using sys.monitoring."""
    TOOL_ID = 2

    def __init__(self):
        self.lines = set()
        self._active = False

    def _on_line(self, code, line_number):
        if code.co_filename.lower().endswith("sut_app.py"):
            self.lines.add(line_number)

    def start(self):
        if self._active:
            return
        mon = sys.monitoring
        try:
            mon.use_tool_id(self.TOOL_ID, "z_cov")
        except ValueError:
            pass
        mon.register_callback(self.TOOL_ID, mon.events.LINE, self._on_line)
        mon.set_events(self.TOOL_ID, mon.events.LINE)
        self._active = True

    def stop(self):
        if not self._active:
            return
        mon = sys.monitoring
        mon.set_events(self.TOOL_ID, 0)
        mon.register_callback(self.TOOL_ID, mon.events.LINE, None)
        try:
            mon.free_tool_id(self.TOOL_ID)
        except ValueError:
            pass
        self._active = False


def abstract_state(snap):
    """Compact semantic business state tuple."""
    page = snap.get("page", "error")
    if page == "error":
        return ("error",)
    role = snap.get("role", "guest")
    cart = snap.get("cart", {})
    n_items = min(len(cart), 2)  # 0, 1, 2+
    has_laptop = int("p_laptop" in cart)
    has_limited = int(cart.get("p_limited", 0) >= 2)
    sub = snap.get("subtotal", 0)
    sub_bucket = 0 if sub == 0 else (1 if sub < 500 else 2)
    coupon = snap.get("coupon", "")
    ship = snap.get("shipping_method", "standard")
    has_addr = int(bool(snap.get("address", "")))
    orders = snap.get("orders", [])
    last_ord = orders[-1]["status"] if orders else "none"
    stock_zero = int(snap.get("stock_limited", 2) == 0)
    return (page, role, n_items, has_laptop, has_limited, sub_bucket, coupon, ship, has_addr, last_ord, stock_zero)


def obs_vector(snap, step_idx, max_steps):
    """Continuous feature vector for neural RL policies (dim = 28)."""
    page = snap.get("page", "error")
    role = snap.get("role", "guest")
    cart = snap.get("cart", {})
    coupon = snap.get("coupon", "")
    ship = snap.get("shipping_method", "standard")
    orders = snap.get("orders", [])
    last_ord = orders[-1]["status"] if orders else "none"

    vec = []
    vec.extend(1.0 if page == p else 0.0 for p in PAGES)           # 8
    vec.extend(1.0 if role == r else 0.0 for r in ROLES)           # 3
    vec.extend(1.0 if coupon == c else 0.0 for c in COUPONS)       # 3
    vec.extend(1.0 if ship == s else 0.0 for s in SHIPPING)        # 2
    vec.extend(1.0 if last_ord == o else 0.0 for o in ORDER_STATUSES)  # 4
    vec.append(min(len(cart) / 3.0, 1.0))                          # 1
    vec.append(min(snap.get("subtotal", 0) / 1000.0, 1.0))         # 1
    vec.append(1.0 if snap.get("subtotal", 0) >= 500 else 0.0)     # 1
    vec.append(1.0 if "p_laptop" in cart else 0.0)                 # 1
    vec.append(min(cart.get("p_limited", 0) / 2.0, 1.0))           # 1
    vec.append(1.0 if snap.get("address", "") else 0.0)            # 1
    vec.append(snap.get("stock_limited", 2) / 2.0)                 # 1
    vec.append(step_idx / max(max_steps, 1))                       # 1
    return np.asarray(vec, dtype=np.float32)


OBS_DIM = 28


class StatefulWebEnv:
    """Real Flask HTTP stateful exploration environment with UI action masking."""

    def __init__(self, max_steps=25):
        self.app = create_sut()
        self.client = self.app.test_client()
        self.max_steps = max_steps
        self.step_count = 0
        self.snap = None

    def reset(self):
        resp = self.client.post("/test/reset")
        self.snap = resp.get_json()
        self.step_count = 0
        return self.snap

    def legal_mask(self, snap=None):
        """Return boolean mask of length N_ACTIONS for UI-reachable controls on current page."""
        s = snap if snap is not None else self.snap
        mask = np.zeros(N_ACTIONS, dtype=bool)
        page = s.get("page", "error")
        if page == "error":
            mask[ACTION_IDX["nav_home"]] = True
            return mask

        # Global header nav always present
        for name in ("nav_home", "nav_help", "nav_cart"):
            mask[ACTION_IDX[name]] = True
        if s.get("role", "guest") == "guest":
            mask[ACTION_IDX["nav_login"]] = True
        else:
            mask[ACTION_IDX["logout"]] = True
            mask[ACTION_IDX["nav_orders"]] = True

        if page in ("home", "product", "help"):
            for name in (
                "filter_elec", "filter_home", "filter_books", "sort_asc", "sort_desc",
                "search_laptop", "search_none", "view_laptop", "view_limited",
                "add_laptop", "add_mouse", "add_mug", "add_limited",
            ):
                mask[ACTION_IDX[name]] = True
        elif page == "login":
            for name in ("login_user", "login_vip", "login_bad"):
                mask[ACTION_IDX[name]] = True
        elif page == "cart":
            cart = s.get("cart", {})
            if "p_laptop" in cart:
                mask[ACTION_IDX["dec_laptop"]] = True
                mask[ACTION_IDX["del_laptop"]] = True
            if "p_limited" in cart:
                mask[ACTION_IDX["inc_limited"]] = True
            if cart:
                for name in ("coupon_save50", "coupon_vip20", "coupon_invalid", "go_checkout"):
                    mask[ACTION_IDX[name]] = True
        elif page == "checkout":
            for name in ("set_addr_valid", "set_addr_empty", "ship_standard", "ship_express", "submit_order"):
                mask[ACTION_IDX[name]] = True
        elif page == "orders":
            if s.get("orders"):
                for name in ("order_cancel", "order_refund", "order_reorder"):
                    mask[ACTION_IDX[name]] = True
        return mask

    def step(self, action_idx):
        name, method, path, data = ACTIONS[action_idx]
        if method == "GET":
            resp = self.client.get(path)
        else:
            resp = self.client.post(path, data=data)
        self.step_count += 1
        snap = resp.get_json()
        self.snap = snap
        done = (self.step_count >= self.max_steps) or (resp.status_code >= 500)
        return snap, done, dict(status=resp.status_code, bugs=snap.get("bugs", []), action=name)
