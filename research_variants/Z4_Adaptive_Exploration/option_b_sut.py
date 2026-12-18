"""Option B: High-dimensional parameterized Flask e-commerce SUT (~90 actions, 12 multi-step bugs).

No internal bug labels are exposed in responses; all 12 bugs are detected exclusively by the
decoupled ExternalParametricOracle from public HTTP state transitions.
"""
from copy import deepcopy
from flask import Flask, jsonify, request, session

PRODUCTS = {
    "p_laptop": {"id": "p_laptop", "name": "Pro Laptop 14", "cat": "electronics", "price": 600, "stock": 5},
    "p_tablet": {"id": "p_tablet", "name": "Air Tablet 11", "cat": "electronics", "price": 450, "stock": 6},
    "p_mouse": {"id": "p_mouse", "name": "Wireless Mouse", "cat": "electronics", "price": 40, "stock": 12},
    "p_cable": {"id": "p_cable", "name": "USB-C Cable", "cat": "electronics", "price": 15, "stock": 20},
    "p_mug": {"id": "p_mug", "name": "Ceramic Mug", "cat": "home", "price": 25, "stock": 12},
    "p_kettle": {"id": "p_kettle", "name": "Electric Kettle", "cat": "home", "price": 80, "stock": 8},
    "p_lamp": {"id": "p_lamp", "name": "Desk Lamp", "cat": "home", "price": 55, "stock": 10},
    "p_book": {"id": "p_book", "name": "Testing Guide", "cat": "books", "price": 60, "stock": 10},
    "p_novel": {"id": "p_novel", "name": "Mystery Novel", "cat": "books", "price": 20, "stock": 15},
    "p_watch": {"id": "p_watch", "name": "Limited Watch", "cat": "accessories", "price": 300, "stock": 2},
    "p_bag": {"id": "p_bag", "name": "Travel Backpack", "cat": "accessories", "price": 120, "stock": 7},
    "p_cap": {"id": "p_cap", "name": "Cotton Cap", "cat": "accessories", "price": 18, "stock": 15},
}

USERS = {
    "user": {"password": "pw", "role": "regular"},
    "vip": {"password": "pw", "role": "vip"},
    "staff": {"password": "pw", "role": "staff"},
}

SHIP_COSTS = {"standard": 15, "express": 35, "pickup": 0, "overnight": 60}


def create_parametric_sut():
    app = Flask(__name__)
    app.secret_key = "z3-option-b-secret"
    app.config["TESTING"] = False

    state = {"products": deepcopy(PRODUCTS), "orders": [], "next_oid": 1}

    def reset_state():
        state["products"] = deepcopy(PRODUCTS)
        state["orders"] = []
        state["next_oid"] = 1

    def cart_subtotal(cart):
        return sum(state["products"][pid]["price"] * qty for pid, qty in cart.items() if pid in state["products"])

    def compute_discount(subtotal, coupon):
        if coupon == "SAVE50":
            return 50
        if coupon == "VIP20":
            return int(subtotal * 0.2)
        if coupon == "BOOKS10":
            return 30
        if coupon == "FREESHIP":
            return 15
        return 0

    def snap(page, flash_msg=""):
        cart = session.get("cart", {})
        role = session.get("role", "guest")
        coupon = session.get("coupon", "")
        ship_m = session.get("shipping_method", "standard")
        ship_c = session.get("shipping_cost", SHIP_COSTS.get(ship_m, 15))
        sub = cart_subtotal(cart)
        disc = compute_discount(sub, coupon)
        gift = 10 if session.get("gift_wrap") else 0
        total = sub + (ship_c if cart else 0) + (gift if cart else 0) - disc
        return jsonify(
            page=page,
            flash=flash_msg,
            user=session.get("user", ""),
            role=role,
            cart=cart,
            subtotal=sub,
            coupon=coupon,
            discount=disc,
            shipping_method=ship_m,
            shipping_cost=ship_c,
            gift_wrap=bool(session.get("gift_wrap", False)),
            address=session.get("address", ""),
            total=total,
            stock_watch=state["products"]["p_watch"]["stock"],
            orders=state["orders"],
        )

    @app.route("/test/reset", methods=["POST"])
    def test_reset():
        reset_state()
        session.clear()
        return snap("home", "reset")

    @app.route("/", methods=["GET"])
    def home():
        cat = request.args.get("cat", "all")
        sort = request.args.get("sort", "default")
        q = request.args.get("q", "").strip().lower()
        pg = request.args.get("p", "1")
        items = list(state["products"].values())
        if cat != "all":
            items = [p for p in items if p["cat"] == cat]
        if q:
            items = [p for p in items if q in p["name"].lower()]
        if sort == "asc":
            items.sort(key=lambda p: p["price"])
        elif sort == "desc":
            items.sort(key=lambda p: -p["price"])
        return snap("home", f"cat={cat},sort={sort},q={q},p={pg},n={len(items)}")

    @app.route("/info/<topic>", methods=["GET"])
    def info_page(topic):
        return snap("info", topic)

    @app.route("/product/<pid>", methods=["GET"])
    def product_page(pid):
        if pid not in state["products"]:
            return snap("home", "404")
        return snap("product", pid)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return snap("login", "form")
        uname = request.form.get("username", "")
        pw = request.form.get("password", "")
        u = USERS.get(uname)
        if not u or u["password"] != pw:
            return snap("login", "invalid")
        old_cart = dict(session.get("cart", {}))
        session["user"] = uname
        session["role"] = u["role"]
        # PBUG_10: guest cart merge clobbers qty > 1
        if uname == "user" and any(q > 1 for q in old_cart.values()):
            session["cart"] = {pid: 1 for pid in old_cart}
        return snap("home", f"ok:{uname}")

    @app.route("/logout", methods=["POST"])
    def logout():
        # PBUG_04: forgets to clear coupon
        session.pop("user", None)
        session.pop("role", None)
        session.pop("address", None)
        return snap("home", "out")

    @app.route("/cart", methods=["GET"])
    def cart_view():
        return snap("cart", "view")

    @app.route("/cart/add", methods=["POST"])
    def cart_add():
        pid = request.form.get("product_id", "")
        if pid not in state["products"]:
            return snap("home", "bad_pid")
        prod = state["products"][pid]
        cart = dict(session.get("cart", {}))
        cur = cart.get(pid, 0)
        if cur + 1 > prod["stock"]:
            return snap("cart", "out_of_stock")
        cart[pid] = cur + 1
        session["cart"] = cart
        # PBUG_05: adding item resets express shipping cost to 0
        if session.get("shipping_method") == "express":
            session["shipping_cost"] = 0
        return snap("cart", f"add:{pid}")

    @app.route("/cart/update", methods=["POST"])
    def cart_update():
        pid = request.form.get("product_id", "")
        op = request.form.get("op", "")
        cart = dict(session.get("cart", {}))
        if pid not in cart:
            return snap("cart", "missing")
        if op == "inc":
            if cart[pid] + 1 <= state["products"][pid]["stock"]:
                cart[pid] += 1
            else:
                return snap("cart", "out_of_stock")
        elif op == "dec":
            if cart[pid] <= 1:
                del cart[pid]
            else:
                cart[pid] -= 1
            # PBUG_01 / PBUG_02 / PBUG_12: forgets to re-validate coupons on shrink/delete
        elif op == "del":
            del cart[pid]
        session["cart"] = cart
        return snap("cart", f"upd:{op}")

    @app.route("/cart/coupon", methods=["POST"])
    def cart_coupon():
        code = request.form.get("code", "")
        cart = session.get("cart", {})
        sub = cart_subtotal(cart)
        role = session.get("role", "guest")
        if code == "SAVE50":
            if sub >= 500:
                session["coupon"] = "SAVE50"
                return snap("cart", "ok_save50")
            return snap("cart", "min_not_met")
        if code == "VIP20":
            if role == "vip" and sub > 0:
                session["coupon"] = "VIP20"
                return snap("cart", "ok_vip20")
            return snap("cart", "vip_denied")
        if code == "BOOKS10":
            has_book = any(state["products"][pid]["cat"] == "books" for pid in cart)
            if has_book:
                session["coupon"] = "BOOKS10"
                return snap("cart", "ok_books10")
            return snap("cart", "no_books")
        if code == "FREESHIP":
            if sub >= 200:
                session["coupon"] = "FREESHIP"
                return snap("cart", "ok_freeship")
            return snap("cart", "min_not_met")
        return snap("cart", "invalid_coupon")

    @app.route("/checkout", methods=["GET", "POST"])
    def checkout():
        if not session.get("user"):
            return snap("login", "auth_req")
        cart = dict(session.get("cart", {}))
        if not cart:
            return snap("cart", "empty")
        if request.method == "GET":
            return snap("checkout", "view")

        act = request.form.get("action", "submit")
        if act == "set_address":
            session["address"] = request.form.get("address", "").strip()
            # Independent injected fault: editing the address loses overnight shipping cost.
            if session.get("shipping_method") == "overnight":
                session["shipping_cost"] = 0
            return snap("checkout", "addr_ok")
        if act == "set_shipping":
            m = request.form.get("method", "standard")
            session["shipping_method"] = m
            session["shipping_cost"] = SHIP_COSTS.get(m, 15)
            # Independent injected fault: changing delivery to pickup loses gift selection.
            if m == "pickup" and session.get("gift_wrap"):
                session["gift_wrap"] = False
            return snap("checkout", f"ship:{m}")
        if act == "toggle_gift":
            session["gift_wrap"] = not bool(session.get("gift_wrap", False))
            return snap("checkout", "gift_toggled")

        addr = session.get("address", "")
        ship_m = session.get("shipping_method", "standard")
        if not addr:
            # PBUG_08: empty address + express crashes 500
            if ship_m == "express":
                return jsonify(page="error", reason="empty_addr_express"), 500
            return snap("checkout", "addr_req")
        # PBUG_11: PO Box + overnight crashes 500
        if "po box" in addr.lower() and ship_m == "overnight":
            return jsonify(page="error", reason="pobox_overnight"), 500

        sub = cart_subtotal(cart)
        disc = compute_discount(sub, session.get("coupon", ""))
        ship_c = session.get("shipping_cost", SHIP_COSTS.get(ship_m, 15))
        gift = 10 if session.get("gift_wrap") else 0
        total = max(0, sub + ship_c + gift - disc)
        for pid, qty in cart.items():
            state["products"][pid]["stock"] -= qty
        oid = state["next_oid"]
        state["next_oid"] += 1
        state["orders"].append(dict(
            id=oid, user=session["user"], items=dict(cart),
            total=total, refunded=0, status="paid",
        ))
        session["cart"] = {}
        session["coupon"] = ""
        session["shipping_method"] = "standard"
        session["shipping_cost"] = 15
        session["gift_wrap"] = False
        return snap("orders", f"created:{oid}")

    @app.route("/orders", methods=["GET", "POST"])
    def orders_view():
        if not session.get("user"):
            return snap("login", "auth_req")
        if request.method == "GET":
            return snap("orders", "list")
        op = request.form.get("op", "")
        u_orders = [o for o in state["orders"] if o["user"] == session["user"]]
        if not u_orders:
            return snap("orders", "none")
        target = u_orders[-1]
        if op == "cancel":
            if target["status"] == "refunded":
                # PBUG_09: cancel after refund
                target["status"] = "cancelled"
                return snap("orders", "cancelled_after_refund")
            if target["status"] == "paid":
                target["status"] = "cancelled"
                # PBUG_03: forgets to restore p_watch stock
                for pid, qty in target["items"].items():
                    if pid != "p_watch":
                        state["products"][pid]["stock"] += qty
                return snap("orders", "cancelled")
            return snap("orders", "already_cancelled")
        if op == "refund":
            if target["status"] in ("paid", "refunded"):
                # PBUG_06: repeated full refund overflows total
                target["refunded"] += target["total"]
                target["status"] = "refunded"
                return snap("orders", "refunded")
            return snap("orders", "cannot_refund")
        if op == "partial_refund":
            if target["status"] == "paid":
                target["refunded"] = min(target["total"], target["refunded"] + target["total"] // 2)
                target["status"] = "partial_refunded"
                return snap("orders", "partial_refunded")
            return snap("orders", "cannot_partial")
        if op == "reorder":
            cart = dict(session.get("cart", {}))
            for pid, qty in target["items"].items():
                # PBUG_07: bypasses stock check
                cart[pid] = cart.get(pid, 0) + qty
            session["cart"] = cart
            return snap("cart", "reordered")
        if op == "invoice":
            return snap("orders", f"invoice:{target['id']}")
        return snap("orders", "unknown")

    return app


class ExternalParametricOracle:
    """Decoupled external business invariant checker for all 12 defects."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.cancelled_watch_qty = 0
        self.prev_status = {}

    def check(self, prev_snap, action_name, next_snap, status_code):
        found = []
        if status_code >= 500:
            reason = next_snap.get("reason", "") if isinstance(next_snap, dict) else ""
            if reason == "empty_addr_express":
                found.append("PBUG_08_EMPTY_ADDR_EXPRESS_500")
            elif reason == "pobox_overnight":
                found.append("PBUG_11_POBOX_OVERNIGHT_500")
            return found

        sub = next_snap.get("subtotal", 0)
        coupon = next_snap.get("coupon", "")
        role = next_snap.get("role", "guest")
        total = next_snap.get("total", 0)
        page = next_snap.get("page", "")
        ship_m = next_snap.get("shipping_method", "standard")
        ship_c = next_snap.get("shipping_cost", 15)
        cart = next_snap.get("cart", {})

        if coupon == "SAVE50" and 0 < sub < 500:
            found.append("PBUG_01_THRESHOLD_COUPON_RETAINED")
        if total < 0:
            found.append("PBUG_02_NEGATIVE_TOTAL")
        if coupon == "VIP20" and role != "vip":
            found.append("PBUG_04_VIP_COUPON_AFTER_LOGOUT")
        if page == "checkout" and ship_m == "express" and ship_c != 35:
            found.append("PBUG_05_EXPRESS_SHIPPING_ZEROED")
        if coupon == "BOOKS10" and cart and not any(PRODUCTS[p]["cat"] == "books" for p in cart if p in PRODUCTS):
            found.append("PBUG_12_CATEGORY_COUPON_RETAINED")
        if coupon == "FREESHIP" and 0 < sub < 200:
            found.append("NEW_FREE_SHIP_AFTER_SHRINK")
        if page == "checkout" and ship_m == "overnight" and ship_c != 60:
            found.append("NEW_OVERNIGHT_COST_AFTER_ADDRESS")
        if action_name == "ship_pickup" and prev_snap and prev_snap.get("gift_wrap") and not next_snap.get("gift_wrap"):
            found.append("NEW_GIFT_LOST_ON_PICKUP")
        if action_name in ("login_user", "login_vip", "login_staff") and prev_snap is not None:
            old_cart = prev_snap.get("cart", {})
            if any(cart.get(pid, 0) < q for pid, q in old_cart.items()):
                found.append("PBUG_10_GUEST_CART_MERGE_CLOBBER")

        for o in next_snap.get("orders", []):
            oid = o["id"]
            pst = self.prev_status.get(oid)
            cst = o["status"]
            if o.get("refunded", 0) > o.get("total", 0):
                found.append("PBUG_06_DOUBLE_REFUND_OVERFLOW")
            if pst == "refunded" and cst == "cancelled":
                found.append("PBUG_09_CANCEL_REFUNDED_ORDER")
            if pst == "paid" and cst == "cancelled":
                self.cancelled_watch_qty += o.get("items", {}).get("p_watch", 0)
            self.prev_status[oid] = cst

        if action_name == "add_p_watch" and next_snap.get("flash") == "out_of_stock":
            if self.cancelled_watch_qty > 0 and next_snap.get("stock_watch", 2) < 2:
                found.append("PBUG_03_CANCEL_STOCK_LEAK")
        if action_name == "order_reorder" and prev_snap is not None:
            prev_stock = prev_snap.get("stock_watch", 2)
            prev_q = prev_snap.get("cart", {}).get("p_watch", 0)
            new_q = cart.get("p_watch", 0)
            if (new_q - prev_q) > prev_stock:
                found.append("PBUG_07_REORDER_STOCK_BYPASS")
        return sorted(set(found))
