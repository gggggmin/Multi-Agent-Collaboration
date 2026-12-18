"""Option A: Real Playwright Chromium End-to-End Browser Exploration on Live HTML E-Commerce SUT.

Starts an isolated HTML Flask e-commerce server in-process on an ephemeral local port, drives it
with real headless Chromium via Playwright (real DOM clicks, form fills, redirects, cookies,
DOM state extraction), and compares Random, BFS-Graph, RB-GoExplore-Count (Option A), and
RB-GoExplore-Contextual-UCB across 5 independent seeds (300 real browser steps each).
"""
from collections import Counter, defaultdict, deque
from copy import deepcopy
import json
from math import sqrt
import logging
import random
import socket
from statistics import mean
import sys
import threading
import time
from flask import Flask, render_template_string, request, redirect, session
import numpy as np
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from integrity import HERE

SEEDS = (3001, 3002, 3003, 3004, 3005)
TOTAL_STEPS = 300
MAX_EP_STEPS = 20
METHODS = ("random", "bfs_graph", "rb_go_explore_count", "rb_go_explore_ctx_ucb")

HTML_PRODUCTS = {
    "p_laptop": {"id": "p_laptop", "name": "Pro Laptop 14", "cat": "electronics", "price": 600, "stock": 5},
    "p_mug": {"id": "p_mug", "name": "Ceramic Mug", "cat": "home", "price": 25, "stock": 10},
    "p_watch": {"id": "p_watch", "name": "Limited Watch", "cat": "accessories", "price": 300, "stock": 2},
    "p_book": {"id": "p_book", "name": "Testing Guide", "cat": "books", "price": 60, "stock": 8},
}

BASE_TPL = """<!doctype html><html><head><title>{{ page }}</title></head>
<body data-page="{{ page }}" data-role="{{ role }}" data-subtotal="{{ subtotal }}"
      data-coupon="{{ coupon }}" data-discount="{{ discount }}" data-ship-method="{{ ship_method }}"
      data-ship-cost="{{ ship_cost }}" data-total="{{ total }}" data-addr="{{ '1' if address else '0' }}"
      data-stock-watch="{{ stock_watch }}" data-last-order="{{ last_order }}"
      data-cart-items="{{ cart|length }}" data-cart-laptop="{{ cart.get('p_laptop', 0) }}"
      data-cart-watch="{{ cart.get('p_watch', 0) }}" data-cart-book="{{ cart.get('p_book', 0) }}"
      data-refunded="{{ last_refunded }}" data-order-total="{{ last_order_total }}">
<nav>
  <a id="nav-home" href="/">Home</a>
  <a id="nav-cart" href="/cart">Cart ({{ cart.values()|sum }})</a>
  <a id="nav-help" href="/help">Help</a>
  {% if role == 'guest' %}
    <a id="nav-login" href="/login">Login</a>
  {% else %}
    <a id="nav-orders" href="/orders">Orders</a>
    <form method="post" action="/logout" style="display:inline"><button id="btn-logout" type="submit">Logout</button></form>
  {% endif %}
</nav>
<div id="flash">{{ flash }}</div>
{{ body|safe }}
</body></html>"""


def create_html_app():
    app = Flask(__name__)
    app.secret_key = "z3-option-a-browser"
    st = {"products": deepcopy(HTML_PRODUCTS), "orders": [], "oid": 1}

    def sub_of(cart):
        return sum(st["products"][p]["price"] * q for p, q in cart.items() if p in st["products"])

    def disc_of(sub, coupon):
        if coupon == "SAVE50":
            return 50
        if coupon == "VIP20":
            return int(sub * 0.2)
        if coupon == "BOOKS10":
            return 30
        return 0

    def render(page, body, flash=""):
        cart = session.get("cart", {})
        role = session.get("role", "guest")
        coupon = session.get("coupon", "")
        sm = session.get("ship_method", "standard")
        sc = session.get("ship_cost", 35 if sm == "express" else 15)
        sub = sub_of(cart)
        disc = disc_of(sub, coupon)
        tot = sub + (sc if cart else 0) - disc
        orders = st["orders"]
        lo = orders[-1] if orders else None
        return render_template_string(
            BASE_TPL, page=page, role=role, cart=cart, subtotal=sub, coupon=coupon, discount=disc,
            ship_method=sm, ship_cost=sc, total=tot, address=session.get("address", ""),
            stock_watch=st["products"]["p_watch"]["stock"],
            last_order=(lo["status"] if lo else "none"),
            last_refunded=(lo["refunded"] if lo else 0),
            last_order_total=(lo["total"] if lo else 0),
            flash=flash, body=body,
        )

    @app.route("/test/reset", methods=["POST", "GET"])
    def reset():
        st["products"] = deepcopy(HTML_PRODUCTS)
        st["orders"] = []
        st["oid"] = 1
        session.clear()
        return redirect("/")

    @app.route("/")
    def home():
        cat = request.args.get("cat", "all")
        sort = request.args.get("sort", "default")
        body = """
        <div id="filters">
          <a id="flt-elec" href="/?cat=electronics">Electronics</a>
          <a id="flt-home" href="/?cat=home">Home</a>
          <a id="flt-books" href="/?cat=books">Books</a>
          <a id="srt-asc" href="/?sort=asc">Price Asc</a>
          <a id="srt-desc" href="/?sort=desc">Price Desc</a>
        </div>
        <div id="catalog">
          <form method="post" action="/cart/add"><input type="hidden" name="pid" value="p_laptop"><button id="add-laptop" type="submit">Add Laptop</button></form>
          <form method="post" action="/cart/add"><input type="hidden" name="pid" value="p_mug"><button id="add-mug" type="submit">Add Mug</button></form>
          <form method="post" action="/cart/add"><input type="hidden" name="pid" value="p_watch"><button id="add-watch" type="submit">Add Watch</button></form>
          <form method="post" action="/cart/add"><input type="hidden" name="pid" value="p_book"><button id="add-book" type="submit">Add Book</button></form>
        </div>"""
        return render("home", body, f"cat={cat},sort={sort}")

    @app.route("/help")
    def help_p():
        return render("help", "<p>Help FAQ</p>", "faq")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            u = request.form.get("username", "")
            p = request.form.get("password", "")
            if (u == "user" and p == "pw") or (u == "vip" and p == "pw"):
                old = dict(session.get("cart", {}))
                session["user"] = u
                session["role"] = "vip" if u == "vip" else "regular"
                if u == "user" and any(q > 1 for q in old.values()):
                    session["cart"] = {k: 1 for k in old}  # BUG: clobber qty > 1
                return redirect("/")
            return render("login", LOGIN_FORM, "invalid_login")
        return render("login", LOGIN_FORM, "form")

    LOGIN_FORM = """
    <form method="post" action="/login">
      <input id="in-user" name="username"><input id="in-pass" name="password">
      <button id="btn-login-submit" type="submit">Sign In</button>
    </form>"""

    @app.route("/logout", methods=["POST"])
    def logout():
        session.pop("user", None)
        session.pop("role", None)
        session.pop("address", None)
        return redirect("/")

    @app.route("/cart")
    def cart():
        c = session.get("cart", {})
        parts = []
        if "p_laptop" in c:
            parts.append('<form method="post" action="/cart/update"><input type="hidden" name="pid" value="p_laptop"><input type="hidden" name="op" value="dec"><button id="dec-laptop" type="submit">Dec Laptop</button></form>')
            parts.append('<form method="post" action="/cart/update"><input type="hidden" name="pid" value="p_laptop"><input type="hidden" name="op" value="del"><button id="del-laptop" type="submit">Del Laptop</button></form>')
        if "p_watch" in c:
            parts.append('<form method="post" action="/cart/update"><input type="hidden" name="pid" value="p_watch"><input type="hidden" name="op" value="inc"><button id="inc-watch" type="submit">Inc Watch</button></form>')
        if "p_book" in c:
            parts.append('<form method="post" action="/cart/update"><input type="hidden" name="pid" value="p_book"><input type="hidden" name="op" value="del"><button id="del-book" type="submit">Del Book</button></form>')
        if c:
            parts.append('<form method="post" action="/cart/coupon"><input id="in-coupon" name="code"><button id="btn-coupon" type="submit">Apply Coupon</button></form>')
            parts.append('<a id="go-checkout" href="/checkout">Proceed to Checkout</a>')
        return render("cart", "".join(parts), "cart")

    @app.route("/cart/add", methods=["POST"])
    def cart_add():
        pid = request.form.get("pid", "")
        if pid in st["products"]:
            c = dict(session.get("cart", {}))
            if c.get(pid, 0) + 1 <= st["products"][pid]["stock"]:
                c[pid] = c.get(pid, 0) + 1
                session["cart"] = c
                if session.get("ship_method") == "express":
                    session["ship_cost"] = 0  # BUG: express shipping zeroed
        return redirect("/cart")

    @app.route("/cart/update", methods=["POST"])
    def cart_upd():
        pid, op = request.form.get("pid", ""), request.form.get("op", "")
        c = dict(session.get("cart", {}))
        if pid in c:
            if op == "inc" and c[pid] + 1 <= st["products"][pid]["stock"]:
                c[pid] += 1
            elif op == "dec":
                if c[pid] <= 1:
                    del c[pid]
                else:
                    c[pid] -= 1
            elif op == "del":
                del c[pid]
            session["cart"] = c
        return redirect("/cart")

    @app.route("/cart/coupon", methods=["POST"])
    def cart_coupon():
        code = request.form.get("code", "")
        c = session.get("cart", {})
        sub = sub_of(c)
        if code == "SAVE50" and sub >= 500:
            session["coupon"] = "SAVE50"
        elif code == "VIP20" and session.get("role") == "vip" and sub > 0:
            session["coupon"] = "VIP20"
        elif code == "BOOKS10" and "p_book" in c:
            session["coupon"] = "BOOKS10"
        return redirect("/cart")

    @app.route("/checkout", methods=["GET", "POST"])
    def checkout():
        if not session.get("user"):
            return redirect("/login")
        c = dict(session.get("cart", {}))
        if not c:
            return redirect("/cart")
        if request.method == "POST":
            act = request.form.get("action", "submit")
            if act == "set_addr":
                session["address"] = request.form.get("address", "").strip()
                return redirect("/checkout")
            if act == "set_ship":
                m = request.form.get("method", "standard")
                session["ship_method"] = m
                session["ship_cost"] = 35 if m == "express" else 15
                return redirect("/checkout")
            if not session.get("address"):
                if session.get("ship_method") == "express":
                    return "Internal Server Error: empty address with express", 500
                return redirect("/checkout")
            sub = sub_of(c)
            disc = disc_of(sub, session.get("coupon", ""))
            sc = session.get("ship_cost", 15)
            tot = max(0, sub + sc - disc)
            for pid, q in c.items():
                st["products"][pid]["stock"] -= q
            oid = st["oid"]
            st["oid"] += 1
            st["orders"].append(dict(id=oid, user=session["user"], items=dict(c), total=tot, refunded=0, status="paid"))
            session["cart"] = {}
            session["coupon"] = ""
            session["ship_method"] = "standard"
            session["ship_cost"] = 15
            return redirect("/orders")
        body = """
        <form method="post" action="/checkout"><input type="hidden" name="action" value="set_addr"><input id="in-addr" name="address"><button id="btn-addr" type="submit">Save Addr</button></form>
        <form method="post" action="/checkout"><input type="hidden" name="action" value="set_ship"><input type="hidden" name="method" value="express"><button id="btn-express" type="submit">Express</button></form>
        <form method="post" action="/checkout"><input type="hidden" name="action" value="submit"><button id="btn-submit-order" type="submit">Submit Order</button></form>"""
        return render("checkout", body, "checkout")

    @app.route("/orders", methods=["GET", "POST"])
    def orders():
        if not session.get("user"):
            return redirect("/login")
        u_ord = [o for o in st["orders"] if o["user"] == session["user"]]
        if request.method == "POST" and u_ord:
            op = request.form.get("op", "")
            tgt = u_ord[-1]
            if op == "cancel":
                if tgt["status"] in ("paid", "refunded"):
                    was_paid = (tgt["status"] == "paid")
                    tgt["status"] = "cancelled"
                    if was_paid:
                        for pid, q in tgt["items"].items():
                            if pid != "p_watch":
                                st["products"][pid]["stock"] += q
            elif op == "refund":
                if tgt["status"] in ("paid", "refunded"):
                    tgt["refunded"] += tgt["total"]
                    tgt["status"] = "refunded"
            elif op == "reorder":
                c = dict(session.get("cart", {}))
                for pid, q in tgt["items"].items():
                    c[pid] = c.get(pid, 0) + q
                session["cart"] = c
                return redirect("/cart")
            return redirect("/orders")
        body = ""
        if u_ord:
            body = """
            <form method="post" action="/orders"><input type="hidden" name="op" value="cancel"><button id="btn-cancel" type="submit">Cancel</button></form>
            <form method="post" action="/orders"><input type="hidden" name="op" value="refund"><button id="btn-refund" type="submit">Refund</button></form>
            <form method="post" action="/orders"><input type="hidden" name="op" value="reorder"><button id="btn-reorder" type="submit">Reorder</button></form>"""
        return render("orders", body, "orders")

    return app


# 27 real Chromium DOM actions (cat_idx for contextual LinUCB)
DOM_ACTIONS = [
    ("nav_home", "#nav-home", None, 0),
    ("nav_cart", "#nav-cart", None, 0),
    ("nav_help", "#nav-help", None, 0),
    ("nav_login", "#nav-login", None, 0),
    ("nav_orders", "#nav-orders", None, 0),
    ("logout", "#btn-logout", None, 2),
    ("flt_elec", "#flt-elec", None, 1),
    ("flt_home", "#flt-home", None, 1),
    ("flt_books", "#flt-books", None, 1),
    ("srt_asc", "#srt-asc", None, 1),
    ("srt_desc", "#srt-desc", None, 1),
    ("add_laptop", "#add-laptop", None, 3),
    ("add_mug", "#add-mug", None, 3),
    ("add_watch", "#add-watch", None, 3),
    ("add_book", "#add-book", None, 3),
    ("login_user", "#btn-login-submit", ("#in-user", "user", "#in-pass", "pw"), 2),
    ("login_vip", "#btn-login-submit", ("#in-user", "vip", "#in-pass", "pw"), 2),
    ("login_bad", "#btn-login-submit", ("#in-user", "user", "#in-pass", "bad"), 2),
    ("dec_laptop", "#dec-laptop", None, 4),
    ("del_laptop", "#del-laptop", None, 4),
    ("inc_watch", "#inc-watch", None, 4),
    ("del_book", "#del-book", None, 4),
    ("coupon_save50", "#btn-coupon", ("#in-coupon", "SAVE50"), 5),
    ("coupon_vip20", "#btn-coupon", ("#in-coupon", "VIP20"), 5),
    ("coupon_books10", "#btn-coupon", ("#in-coupon", "BOOKS10"), 5),
    ("coupon_bad", "#btn-coupon", ("#in-coupon", "INVALID"), 5),
    ("go_checkout", "#go-checkout", None, 6),
    ("addr_valid", "#btn-addr", ("#in-addr", "123 Main St"), 6),
    ("addr_empty", "#btn-addr", ("#in-addr", ""), 6),
    ("ship_express", "#btn-express", None, 6),
    ("submit_order", "#btn-submit-order", None, 7),
    ("order_cancel", "#btn-cancel", None, 8),
    ("order_refund", "#btn-refund", None, 8),
    ("order_reorder", "#btn-reorder", None, 8),
]
N_DOM_ACTIONS = len(DOM_ACTIONS)


def read_dom_state(page, status_code):
    if status_code >= 500:
        return dict(page="error", status=status_code)
    d = page.evaluate("""() => {
        const b = document.body.dataset;
        const vis = (sel) => !!document.querySelector(sel);
        return {
            page: b.page || 'error', role: b.role || 'guest',
            subtotal: parseInt(b.subtotal || '0', 10), coupon: b.coupon || '',
            discount: parseInt(b.discount || '0', 10), ship_method: b.shipMethod || 'standard',
            ship_cost: parseInt(b.shipCost || '15', 10), total: parseInt(b.total || '0', 10),
            addr: b.addr === '1', stock_watch: parseInt(b.stockWatch || '2', 10),
            last_order: b.lastOrder || 'none', cart_items: parseInt(b.cartItems || '0', 10),
            cart_laptop: parseInt(b.cartLaptop || '0', 10), cart_watch: parseInt(b.cartWatch || '0', 10),
            cart_book: parseInt(b.cartBook || '0', 10), refunded: parseInt(b.refunded || '0', 10),
            order_total: parseInt(b.orderTotal || '0', 10),
            present: Array.from(document.querySelectorAll('[id]')).map(el => '#' + el.id)
        };
    }""")
    d["status"] = status_code
    return d


def dom_abstract(d):
    if d["page"] == "error":
        return ("error",)
    sub_b = 0 if d["subtotal"] == 0 else (1 if d["subtotal"] < 500 else 2)
    return (
        d["page"], d["role"], min(d["cart_items"], 2), sub_b,
        int(d["cart_book"] > 0), int(d["cart_watch"] >= 2),
        d["coupon"], d["ship_method"], int(d["addr"]), d["last_order"],
    )


def dom_legal(d):
    if d["page"] == "error":
        return [0]
    pres = set(d["present"])
    return [i for i, (_n, sel, _f, _c) in enumerate(DOM_ACTIONS) if sel in pres]


def check_dom_bugs(prev_d, aname, cur_d):
    found = []
    if cur_d["status"] >= 500:
        return ["DOM_BUG_08_EMPTY_ADDR_EXPRESS_500"]
    if cur_d["coupon"] == "SAVE50" and 0 < cur_d["subtotal"] < 500:
        found.append("DOM_BUG_01_THRESHOLD_COUPON")
    if cur_d["total"] < 0:
        found.append("DOM_BUG_02_NEGATIVE_TOTAL")
    if cur_d["coupon"] == "VIP20" and cur_d["role"] != "vip":
        found.append("DOM_BUG_04_VIP_AFTER_LOGOUT")
    if cur_d["page"] == "checkout" and cur_d["ship_method"] == "express" and cur_d["ship_cost"] != 35:
        found.append("DOM_BUG_05_EXPRESS_ZEROED")
    if cur_d["coupon"] == "BOOKS10" and cur_d["cart_items"] > 0 and cur_d["cart_book"] == 0:
        found.append("DOM_BUG_12_BOOK_COUPON_RETAINED")
    if cur_d["refunded"] > cur_d["order_total"] and cur_d["order_total"] > 0:
        found.append("DOM_BUG_06_DOUBLE_REFUND")
    if prev_d and prev_d["last_order"] == "refunded" and cur_d["last_order"] == "cancelled":
        found.append("DOM_BUG_09_CANCEL_REFUNDED")
    if prev_d and aname == "login_user" and prev_d["cart_watch"] > 1 and cur_d["cart_watch"] == 1:
        found.append("DOM_BUG_10_LOGIN_CLOBBER_QTY")
    if prev_d and aname == "order_reorder" and (cur_d["cart_watch"] - prev_d["cart_watch"]) > prev_d["stock_watch"]:
        found.append("DOM_BUG_07_REORDER_STOCK_BYPASS")
    return found


class BrowserLinUCB:
    def __init__(self, dim=18, alpha=1.2):
        self.A_inv = np.eye(dim, dtype=np.float64)
        self.b = np.zeros(dim, dtype=np.float64)
        self.alpha = alpha

    @staticmethod
    def ctx(d, a_idx):
        pages = ("home", "help", "login", "cart", "checkout", "orders", "error")
        v = [1.0 if d["page"] == p else 0.0 for p in pages]  # 7
        v.append(0.0 if d["role"] == "guest" else 1.0)       # 1
        v.append(1.0 if d["cart_items"] > 0 else 0.0)        # 1
        cat = [0.0] * 9
        cat[DOM_ACTIONS[a_idx][3]] = 1.0
        return np.asarray(v + cat, dtype=np.float64)

    def select(self, d, legal, rng):
        theta = self.A_inv @ self.b
        best_a, best_s = legal[0], -1e9
        for a in legal:
            x = self.ctx(d, a)
            sc = float(theta @ x) + self.alpha * sqrt(max(float(x @ (self.A_inv @ x)), 0.0)) + rng.uniform(0, 1e-4)
            if sc > best_s:
                best_s, best_a = sc, a
        return best_a

    def update(self, d, a_idx, reward):
        x = self.ctx(d, a_idx)
        Ax = self.A_inv @ x
        self.A_inv -= np.outer(Ax, Ax) / (1.0 + float(x @ Ax))
        self.b += reward * x


def run_browser_seed(page, base_url, method, seed):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    edges = defaultdict(dict)
    state_visits = Counter()
    sa_visits = Counter()
    trans_visits = Counter()
    legal_map = {}
    page_visits = Counter()
    best_path_to = {}
    state_min_depth = {}
    found_bugs = {}
    bug_area = 0.0
    return_steps = 0
    bandit = BrowserLinUCB() if method == "rb_go_explore_ctx_ucb" else None

    def unv(st):
        return [a for a in legal_map.get(st, ()) if sa_visits[(st, a)] == 0]

    def shortest_unv(start):
        if unv(start):
            return start, []
        q = deque([(start, [])])
        vis = {start}
        while q:
            u, pth = q.popleft()
            if len(pth) >= 10:
                continue
            for act, ncnt in edges.get(u, {}).items():
                v = ncnt.most_common(1)[0][0]
                if v in vis:
                    continue
                np_p = pth + [act]
                if unv(v):
                    return v, np_p
                vis.add(v)
                q.append((v, np_p))
        return None, []

    def pick_ret():
        cands = [u for u, p in best_path_to.items() if p and len(p) <= 10 and unv(u)]
        if not cands:
            cands = [u for u, p in best_path_to.items() if p and len(p) <= 10]
        if not cands:
            return deque()
        by_p = defaultdict(list)
        for u in cands:
            by_p[u[0]].append(u)
        ps = list(by_p.keys())
        cp = rng.choices(ps, weights=[1.0 / sqrt(page_visits[p] + 1.0) for p in ps], k=1)[0]
        pc = by_p[cp]
        ws = [((len(unv(u)) + 0.5) / sqrt(state_visits[u] + 1.0)) * (1.0 + 0.35 * state_min_depth.get(u, 0)) for u in pc]
        return deque(best_path_to[rng.choices(pc, weights=ws, k=1)[0]])

    def reset_ep():
        resp = page.goto(base_url + "/test/reset", wait_until="domcontentloaded")
        d = read_dom_state(page, resp.status if resp else 200)
        st = dom_abstract(d)
        leg = dom_legal(d)
        state_visits[st] += 1
        page_visits[st[0]] += 1
        legal_map.setdefault(st, leg)
        if st not in best_path_to:
            best_path_to[st] = []
            state_min_depth[st] = 0
        return d, st, leg

    d, s, legal = reset_ep()
    ep_step = 0
    ep_path = []
    plan_q = deque()

    for step_i in range(1, TOTAL_STEPS + 1):
        in_return = False
        if method == "random":
            a = rng.choice(legal)
        elif method == "bfs_graph":
            if not plan_q:
                tgt, pth = shortest_unv(s)
                if tgt is not None:
                    for pa in pth:
                        plan_q.append((pa, True))
                    plan_q.append((rng.choice(unv(tgt)), False))
            if plan_q and plan_q[0][0] in legal:
                a, in_return = plan_q.popleft()
            else:
                plan_q.clear()
                a = rng.choice(legal)
        else:
            if plan_q and plan_q[0] in legal:
                a = plan_q.popleft()
                in_return = True
            else:
                plan_q.clear()
                u_acts = [x for x in unv(s) if x in legal]
                eff = u_acts if u_acts else legal
                if method == "rb_go_explore_count":
                    def sc_c(i):
                        cnt = sa_visits[(s, i)]
                        if cnt == 0:
                            return (10.0, rng.random())
                        nx = edges[s].get(i)
                        if nx:
                            nxt = nx.most_common(1)[0][0]
                            return (1.0 / sqrt(state_visits[nxt] + 1) + 0.5 / sqrt(cnt + 1), rng.random())
                        return (1.0 / sqrt(cnt + 1), rng.random())
                    a = max(eff, key=sc_c)
                else:
                    a = bandit.select(d, eff, rng)

        if in_return:
            return_steps += 1

        aname, sel, fills, _cat = DOM_ACTIONS[a]
        if d["page"] == "error":
            resp = page.goto(base_url + "/", wait_until="domcontentloaded")
            status = resp.status if resp else 200
        else:
            status = 200
            for attempt in range(3):
                try:
                    if fills:
                        for k in range(0, len(fills), 2):
                            page.fill(fills[k], fills[k + 1])
                    with page.expect_navigation(wait_until="domcontentloaded", timeout=10000) as nav_info:
                        page.click(sel)
                    resp = nav_info.value
                    status = resp.status if resp else 200
                    break
                except Exception:
                    if attempt == 2:
                        resp = page.goto(base_url + "/", wait_until="domcontentloaded")
                        status = resp.status if resp else 200
                    else:
                        time.sleep(0.05)

        d_next = read_dom_state(page, status)
        ep_step += 1
        ep_path.append(a)
        done = (ep_step >= MAX_EP_STEPS) or (status >= 500)

        for b in check_dom_bugs(d, aname, d_next):
            if b not in found_bugs:
                found_bugs[b] = step_i
        bug_area += len(found_bugs)

        s_next = dom_abstract(d_next)
        leg_next = dom_legal(d_next)
        is_new_t = (trans_visits[(s, a, s_next)] == 0)
        state_visits[s_next] += 1
        page_visits[s_next[0]] += 1
        sa_visits[(s, a)] += 1
        trans_visits[(s, a, s_next)] += 1
        legal_map.setdefault(s_next, leg_next)
        edges[s].setdefault(a, Counter())[s_next] += 1
        if s_next not in best_path_to or len(ep_path) < len(best_path_to[s_next]):
            best_path_to[s_next] = list(ep_path)
            state_min_depth[s_next] = len(ep_path)

        if bandit is not None and not in_return:
            rew = (
                1.5 / sqrt(state_visits[s_next])
                + 0.8 / sqrt(trans_visits[(s, a, s_next)])
                + 1.0 / sqrt(page_visits[s_next[0]])
                - (0.3 if (s_next == s and not is_new_t) else 0.0)
            )
            bandit.update(d, a, rew)

        if done:
            d, s, legal = reset_ep()
            ep_step = 0
            ep_path = []
            plan_q = deque() if method in ("random", "bfs_graph") else (pick_ret() if rng.random() < 0.75 else deque())
        else:
            d, s, legal = d_next, s_next, leg_next

    return dict(
        method=method,
        seed=seed,
        bugs=len(found_bugs),
        bug_auc=round(bug_area / TOTAL_STEPS, 4),
        states=len(state_visits),
        return_ratio_pct=round(return_steps / TOTAL_STEPS * 100, 2),
        wall_sec=round(time.perf_counter() - t0, 2),
        bugs_found=found_bugs,
    )


def main():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app = create_html_app()
    server = make_server("127.0.0.1", port, app, threaded=True)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"

    all_runs = {m: [] for m in METHODS}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        for m in METHODS:
            for s in SEEDS:
                ctx = browser.new_context()
                pg = ctx.new_page()
                res = run_browser_seed(pg, base_url, m, s)
                ctx.close()
                all_runs[m].append(res)
            rs = all_runs[m]
            bl = [r["bugs"] for r in rs]
            uniq = len({b for r in rs for b in r["bugs_found"]})
            print(
                f"[Chromium] {m:22s} | bugs={mean(bl):4.2f} [{min(bl)}-{max(bl)}] (union={uniq}/9) | "
                f"AUC={mean(r['bug_auc'] for r in rs):5.3f} | states={mean(r['states'] for r in rs):5.1f} | "
                f"ret%={mean(r['return_ratio_pct'] for r in rs):4.1f}% | time={mean(r['wall_sec'] for r in rs):5.2f}s",
                flush=True,
            )
        browser.close()
    server.shutdown()
    (HERE / "option_a_browser_results.json").write_text(json.dumps(dict(runs=all_runs), indent=2), encoding="utf-8")
    print("Saved -> option_a_browser_results.json")


if __name__ == "__main__":
    main()
