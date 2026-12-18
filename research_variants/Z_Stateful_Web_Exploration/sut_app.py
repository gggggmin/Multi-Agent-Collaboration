"""Isolated stateful Flask e-commerce SUT for Z_Stateful_Web_Exploration.

Extends target_app/app.py with multi-step business workflows (auth/VIP, catalog filters/sort/search,
multi-item cart, stock limits, threshold & VIP coupons, address/shipping, checkout, orders,
cancel, refund, reorder) and 10 realistic multi-step stateful business bugs detected by universal
runtime invariant checks + HTTP 500 detection.
"""
from copy import deepcopy
from flask import Flask, jsonify, request, session


INITIAL_PRODUCTS = {
    "p_laptop": {"id": "p_laptop", "name": "Pro Laptop 14", "category": "electronics", "price": 600, "stock": 5},
    "p_mouse": {"id": "p_mouse", "name": "Wireless Mouse", "category": "electronics", "price": 40, "stock": 10},
    "p_mug": {"id": "p_mug", "name": "Ceramic Mug", "category": "home", "price": 25, "stock": 10},
    "p_limited": {"id": "p_limited", "name": "Limited Watch", "category": "accessories", "price": 300, "stock": 2},
    "p_book": {"id": "p_book", "name": "Testing Guide", "category": "books", "price": 60, "stock": 8},
}

USERS = {
    "user": {"password": "pw", "role": "regular"},
    "vip": {"password": "pw", "role": "vip"},
}


def create_sut():
    app = Flask(__name__)
    app.secret_key = "z-stateful-exploration-secret"
    app.config["TESTING"] = False  # let 500 propagate as HTTP 500 response

    state = {
        "products": deepcopy(INITIAL_PRODUCTS),
        "orders": [],
        "next_order_id": 1,
        "last_bugs": [],
    }

    def reset_state():
        state["products"] = deepcopy(INITIAL_PRODUCTS)
        state["orders"] = []
        state["next_order_id"] = 1
        state["last_bugs"] = []

    def cart_subtotal(cart):
        return sum(state["products"][pid]["price"] * qty for pid, qty in cart.items() if pid in state["products"])

    def compute_discount(subtotal, coupon, role):
        if coupon == "SAVE50":
            return 50
        if coupon == "VIP20":
            return int(subtotal * 0.2)
        return 0

    def compute_shipping(method):
        return 35 if method == "express" else 15

    def snapshot(page, flash_msg=""):
        cart = session.get("cart", {})
        role = session.get("role", "guest")
        coupon = session.get("coupon", "")
        shipping_method = session.get("shipping_method", "standard")
        shipping_cost = session.get("shipping_cost", compute_shipping(shipping_method))
        subtotal = cart_subtotal(cart)
        discount = compute_discount(subtotal, coupon, role)
        total = subtotal + (shipping_cost if cart else 0) - discount

        # Universal runtime invariant oracle (bug-agnostic checks)
        bugs = list(state["last_bugs"])
        state["last_bugs"] = []
        if coupon == "SAVE50" and 0 < subtotal < 500:
            bugs.append("BUG_01_DISCOUNT_RETAINED_BELOW_THRESHOLD")
        if total < 0:
            bugs.append("BUG_02_NEGATIVE_TOTAL_COUPON_STACK")
        if coupon == "VIP20" and role != "vip":
            bugs.append("BUG_04_VIP_DISCOUNT_LEAKS_AFTER_LOGOUT")
        if page == "checkout" and shipping_method == "express" and shipping_cost != 35:
            bugs.append("BUG_05_EXPRESS_SHIPPING_LOST_ON_COUPON_UPDATE")

        return jsonify(
            page=page,
            flash=flash_msg,
            user=session.get("user", ""),
            role=role,
            cart=cart,
            subtotal=subtotal,
            coupon=coupon,
            discount=discount,
            shipping_method=shipping_method,
            shipping_cost=shipping_cost,
            address=session.get("address", ""),
            total=total,
            stock_limited=state["products"]["p_limited"]["stock"],
            orders=state["orders"],
            bugs=sorted(set(bugs)),
        )

    @app.route("/test/reset", methods=["POST"])
    def test_reset():
        reset_state()
        session.clear()
        return snapshot("home", "reset")

    @app.route("/", methods=["GET"])
    def home():
        cat = request.args.get("cat", "all")
        sort = request.args.get("sort", "default")
        q = request.args.get("q", "").strip().lower()
        pg = request.args.get("p", "1")
        items = list(state["products"].values())
        if cat != "all":
            items = [p for p in items if p["category"] == cat]
        if q:
            items = [p for p in items if q in p["name"].lower()]
        if sort == "asc":
            items.sort(key=lambda p: p["price"])
        elif sort == "desc":
            items.sort(key=lambda p: -p["price"])
        return snapshot("home", f"cat={cat},sort={sort},q={q},p={pg},n={len(items)}")

    @app.route("/help", methods=["GET"])
    def help_page():
        return snapshot("help", "faq")

    @app.route("/product/<pid>", methods=["GET"])
    def product_detail(pid):
        if pid not in state["products"]:
            return snapshot("home", "not_found")
        return snapshot("product", pid)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return snapshot("login", "form")
        uname = request.form.get("username", "")
        pw = request.form.get("password", "")
        u = USERS.get(uname)
        if not u or u["password"] != pw:
            return snapshot("login", "invalid_login")
        old_cart = dict(session.get("cart", {}))
        session["user"] = uname
        session["role"] = u["role"]
        # BUG 10: guest cart merge clobbers quantities > 1 to 1 when logging in as regular user
        if uname == "user" and any(qty > 1 for qty in old_cart.values()):
            session["cart"] = {pid: 1 for pid in old_cart}
            state["last_bugs"].append("BUG_10_GUEST_CART_MERGE_CLOBBERS_QTY")
        return snapshot("home", f"logged_in:{uname}")

    @app.route("/logout", methods=["POST"])
    def logout():
        # BUG 04: forgets to clear session["coupon"] on logout!
        session.pop("user", None)
        session.pop("role", None)
        session.pop("address", None)
        return snapshot("home", "logged_out")

    @app.route("/cart", methods=["GET"])
    def cart_view():
        return snapshot("cart", "view")

    @app.route("/cart/add", methods=["POST"])
    def cart_add():
        pid = request.form.get("product_id", "")
        if pid not in state["products"]:
            return snapshot("home", "invalid_product")
        prod = state["products"][pid]
        cart = dict(session.get("cart", {}))
        cur = cart.get(pid, 0)
        if cur + 1 > prod["stock"]:
            # Check if stock leaked from a cancelled order
            cancelled_qty = sum(
                o["items"].get(pid, 0) for o in state["orders"] if o["status"] == "cancelled"
            )
            if cancelled_qty > 0 and prod["stock"] < INITIAL_PRODUCTS[pid]["stock"]:
                state["last_bugs"].append("BUG_03_CANCEL_STOCK_LEAK")
            return snapshot("cart", "out_of_stock")
        cart[pid] = cur + 1
        session["cart"] = cart
        # BUG 05: adding an item in cart resets shipping_cost to 0 while keeping shipping_method='express'
        if session.get("shipping_method") == "express":
            session["shipping_cost"] = 0
        return snapshot("cart", f"added:{pid}")

    @app.route("/cart/update", methods=["POST"])
    def cart_update():
        pid = request.form.get("product_id", "")
        op = request.form.get("op", "")
        cart = dict(session.get("cart", {}))
        if pid not in cart:
            return snapshot("cart", "missing_item")
        if op == "inc":
            if cart[pid] + 1 <= state["products"][pid]["stock"]:
                cart[pid] += 1
            else:
                return snapshot("cart", "out_of_stock")
        elif op == "dec":
            if cart[pid] <= 1:
                del cart[pid]
            else:
                cart[pid] -= 1
            # BUG 01 & 02: forgets to re-validate SAVE50 minimum threshold when cart shrinks!
        elif op == "del":
            del cart[pid]
            # BUG 02: deleting high-price item while SAVE50 active can make total < 0!
        session["cart"] = cart
        return snapshot("cart", f"updated:{op}")

    @app.route("/cart/coupon", methods=["POST"])
    def cart_coupon():
        code = request.form.get("code", "")
        cart = session.get("cart", {})
        subtotal = cart_subtotal(cart)
        role = session.get("role", "guest")
        if code == "SAVE50":
            if subtotal >= 500:
                session["coupon"] = "SAVE50"
                return snapshot("cart", "coupon_ok")
            return snapshot("cart", "coupon_min_not_met")
        if code == "VIP20":
            if role == "vip" and subtotal > 0:
                session["coupon"] = "VIP20"
                return snapshot("cart", "coupon_vip_ok")
            return snapshot("cart", "coupon_vip_denied")
        return snapshot("cart", "coupon_invalid")

    @app.route("/checkout", methods=["GET", "POST"])
    def checkout():
        if not session.get("user"):
            return snapshot("login", "auth_required")
        cart = dict(session.get("cart", {}))
        if not cart:
            return snapshot("cart", "empty_cart")
        if request.method == "GET":
            return snapshot("checkout", "view")

        action = request.form.get("action", "submit")
        if action == "set_address":
            session["address"] = request.form.get("address", "").strip()
            return snapshot("checkout", "address_saved")
        if action == "set_shipping":
            m = request.form.get("method", "standard")
            session["shipping_method"] = m
            session["shipping_cost"] = compute_shipping(m)
            return snapshot("checkout", f"shipping:{m}")

        # Submit order
        address = session.get("address", "")
        shipping_method = session.get("shipping_method", "standard")
        if not address:
            # BUG 08: submitting empty address with express shipping crashes server (HTTP 500)
            if shipping_method == "express":
                state["last_bugs"].append("BUG_08_CHECKOUT_EMPTY_ADDRESS_EXPRESS_CRASH")
                return jsonify(page="error", bugs=["BUG_08_CHECKOUT_EMPTY_ADDRESS_EXPRESS_CRASH"]), 500
            return snapshot("checkout", "address_required")

        subtotal = cart_subtotal(cart)
        discount = compute_discount(subtotal, session.get("coupon", ""), session.get("role", "guest"))
        shipping_cost = session.get("shipping_cost", compute_shipping(shipping_method))
        total = subtotal + shipping_cost - discount

        for pid, qty in cart.items():
            state["products"][pid]["stock"] -= qty

        oid = state["next_order_id"]
        state["next_order_id"] += 1
        order = {
            "id": oid,
            "user": session["user"],
            "items": dict(cart),
            "total": max(0, total),
            "refunded": 0,
            "status": "paid",
        }
        state["orders"].append(order)
        session["cart"] = {}
        session["coupon"] = ""
        session["shipping_method"] = "standard"
        session["shipping_cost"] = 15
        return snapshot("orders", f"order_created:{oid}")

    @app.route("/orders", methods=["GET", "POST"])
    def orders_view():
        if not session.get("user"):
            return snapshot("login", "auth_required")
        if request.method == "GET":
            return snapshot("orders", "list")

        op = request.form.get("op", "")
        user_orders = [o for o in state["orders"] if o["user"] == session["user"]]
        if not user_orders:
            return snapshot("orders", "no_orders")
        target = user_orders[-1]

        if op == "cancel":
            if target["status"] == "refunded":
                # BUG 09: allows cancelling an already refunded order
                target["status"] = "cancelled"
                state["last_bugs"].append("BUG_09_CANCEL_ALREADY_REFUNDED_ORDER")
                return snapshot("orders", "cancelled_after_refund")
            if target["status"] == "paid":
                target["status"] = "cancelled"
                # BUG 03: forgets to restore stock for p_limited when cancelled!
                for pid, qty in target["items"].items():
                    if pid != "p_limited":
                        state["products"][pid]["stock"] += qty
                return snapshot("orders", "cancelled")
            return snapshot("orders", "already_cancelled")

        if op == "refund":
            if target["status"] in ("paid", "refunded"):
                # BUG 06: allows repeated refund on already refunded order -> refunded > total
                target["refunded"] += target["total"]
                target["status"] = "refunded"
                if target["refunded"] > target["total"]:
                    state["last_bugs"].append("BUG_06_DOUBLE_REFUND_OVERFLOW")
                return snapshot("orders", "refunded")
            return snapshot("orders", "cannot_refund")

        if op == "reorder":
            cart = dict(session.get("cart", {}))
            for pid, qty in target["items"].items():
                # BUG 07: reorder bypasses stock check!
                if qty > state["products"][pid]["stock"]:
                    state["last_bugs"].append("BUG_07_REORDER_BYPASSES_STOCK_LIMIT")
                cart[pid] = cart.get(pid, 0) + qty
            session["cart"] = cart
            return snapshot("cart", "reordered")

        return snapshot("orders", "unknown_op")

    return app
