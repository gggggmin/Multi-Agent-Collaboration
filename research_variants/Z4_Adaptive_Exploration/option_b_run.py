"""Option B Benchmark: High-Dimensional Parameterized Web Space (~91 actions, 12 multi-step bugs).

Tests whether learned generalization (PPO or Contextual LinUCB) beats tabular count_greedy and
bfs_graph when |S x A| >> budget (5,000 steps), with ZERO bug-label reward (r_bug = 0) and
decoupled ExternalParametricOracle across 15 independent seeds (2001..2015).
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
from math import sqrt
import random
from statistics import mean, median
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from integrity import HERE
from option_b_sut import ExternalParametricOracle, PRODUCTS, create_parametric_sut

SEEDS = tuple(range(2001, 2016))  # 15 brand-new independent seeds
TOTAL_STEPS = 5000
MAX_EP_STEPS = 25
METHODS = (
    "bfs_graph",
    "sel_uniform",
    "sel_count_greedy",
    "sel_frozen_net",
    "sel_ppo_blind",
    "sel_ctx_ucb_blind",
)

PAGES = ("home", "info", "product", "login", "cart", "checkout", "orders", "error")
ROLES = ("guest", "regular", "vip", "staff")
COUPONS = ("", "SAVE50", "VIP20", "BOOKS10", "FREESHIP")
SHIPS = ("standard", "express", "pickup", "overnight")
ORD_ST = ("none", "paid", "cancelled", "refunded", "partial_refunded")

# Build 91 realistic parameterized Web actions with domain-agnostic action-category tags
ACTIONS = []
ACTION_FEATS = []


def add_act(name, method, path, data, cat_idx, param_norm=0.0):
    ACTIONS.append((name, method, path, data))
    # 10-dim generic action feature vector: 9 action categories + 1 normalized parameter magnitude
    v = [0.0] * 10
    v[cat_idx] = 1.0
    v[9] = param_norm
    ACTION_FEATS.append(v)


# Cat 0: global nav (5)
add_act("nav_home", "GET", "/", {}, 0)
add_act("nav_login", "GET", "/login", {}, 0)
add_act("nav_cart", "GET", "/cart", {}, 0)
add_act("nav_orders", "GET", "/orders", {}, 0)
add_act("nav_faq", "GET", "/info/faq", {}, 0)

# Cat 1: shallow catalog/info distractors (22)
for topic in ("about", "shipping_policy", "returns", "privacy"):
    add_act(f"info_{topic}", "GET", f"/info/{topic}", {}, 1)
for cat in ("electronics", "home", "books", "accessories"):
    add_act(f"cat_{cat}_asc", "GET", f"/?cat={cat}&sort=asc", {}, 1)
    add_act(f"cat_{cat}_desc", "GET", f"/?cat={cat}&sort=desc", {}, 1)
for q in ("laptop", "mug", "book", "watch", "zzz", "sale"):
    add_act(f"search_{q}", "GET", f"/?q={q}", {}, 1)
for pg in (1, 2, 3):
    add_act(f"page_{pg}", "GET", f"/?p={pg}", {}, 1)
add_act("view_laptop", "GET", "/product/p_laptop", {}, 1)

# Cat 2: auth actions (6)
add_act("login_user", "POST", "/login", {"username": "user", "password": "pw"}, 2, 0.5)
add_act("login_vip", "POST", "/login", {"username": "vip", "password": "pw"}, 2, 1.0)
add_act("login_staff", "POST", "/login", {"username": "staff", "password": "pw"}, 2, 0.8)
add_act("login_bad1", "POST", "/login", {"username": "user", "password": "bad"}, 2, 0.1)
add_act("login_bad2", "POST", "/login", {"username": "ghost", "password": "pw"}, 2, 0.1)
add_act("logout", "POST", "/logout", {}, 2, 0.0)

# Cat 3: add-to-cart for all 12 products (12)
for pid, pinfo in PRODUCTS.items():
    add_act(f"add_{pid}", "POST", "/cart/add", {"product_id": pid}, 3, min(pinfo["price"] / 600.0, 1.0))

# Cat 4: cart update inc/dec/del for key products (18)
for pid in ("p_laptop", "p_tablet", "p_watch", "p_book", "p_mug", "p_cable"):
    add_act(f"inc_{pid}", "POST", "/cart/update", {"product_id": pid, "op": "inc"}, 4, 0.6)
    add_act(f"dec_{pid}", "POST", "/cart/update", {"product_id": pid, "op": "dec"}, 4, 0.4)
    add_act(f"del_{pid}", "POST", "/cart/update", {"product_id": pid, "op": "del"}, 4, 0.2)

# Cat 5: coupon codes (8: 4 valid + 4 invalid/expired)
for code, pnorm in (
    ("SAVE50", 1.0), ("VIP20", 0.9), ("BOOKS10", 0.7), ("FREESHIP", 0.6),
    ("EXPIRED1", 0.1), ("BADCODE2", 0.1), ("TEST99", 0.1), ("NONE", 0.1),
):
    add_act(f"coupon_{code}", "POST", "/cart/coupon", {"code": code}, 5, pnorm)

# Cat 6: checkout config (10)
add_act("go_checkout", "GET", "/checkout", {}, 6, 0.8)
add_act("addr_domestic", "POST", "/checkout", {"action": "set_address", "address": "123 Main St"}, 6, 0.9)
add_act("addr_intl", "POST", "/checkout", {"action": "set_address", "address": "45 Queen Rd UK"}, 6, 0.8)
add_act("addr_pobox", "POST", "/checkout", {"action": "set_address", "address": "PO Box 998"}, 6, 0.5)
add_act("addr_empty", "POST", "/checkout", {"action": "set_address", "address": ""}, 6, 0.2)
for sm, pn in (("standard", 0.4), ("express", 0.8), ("pickup", 0.3), ("overnight", 1.0)):
    add_act(f"ship_{sm}", "POST", "/checkout", {"action": "set_shipping", "method": sm}, 6, pn)
add_act("toggle_gift", "POST", "/checkout", {"action": "toggle_gift"}, 6, 0.5)

# Cat 7: submit order (1)
add_act("submit_order", "POST", "/checkout", {"action": "submit"}, 7, 1.0)

# Cat 8: order lifecycle ops (5)
for op, pn in (("cancel", 0.9), ("refund", 1.0), ("partial_refund", 0.7), ("reorder", 0.8), ("invoice", 0.3)):
    add_act(f"order_{op}", "POST", "/orders", {"op": op}, 8, pn)

N_ACTIONS = len(ACTIONS)
ACTION_IDX = {name: i for i, (name, _, _, _) in enumerate(ACTIONS)}
ACTION_FEATS_NP = np.asarray(ACTION_FEATS, dtype=np.float32)  # (N_ACTIONS, 10)
OBS_DIM = 32


class LineCov:
    TOOL_ID = 3

    def __init__(self):
        self.lines = set()
        self._on = False

    def _cb(self, code, line):
        if code.co_filename.lower().endswith("option_b_sut.py"):
            self.lines.add(line)

    def start(self):
        if self._on:
            return
        m = sys.monitoring
        try:
            m.use_tool_id(self.TOOL_ID, "z3_cov")
        except ValueError:
            pass
        m.register_callback(self.TOOL_ID, m.events.LINE, self._cb)
        m.set_events(self.TOOL_ID, m.events.LINE)
        self._on = True

    def stop(self):
        if not self._on:
            return
        m = sys.monitoring
        m.set_events(self.TOOL_ID, 0)
        m.register_callback(self.TOOL_ID, m.events.LINE, None)
        try:
            m.free_tool_id(self.TOOL_ID)
        except ValueError:
            pass
        self._on = False


def abstract_state(snap):
    page = snap.get("page", "error")
    if page == "error":
        return ("error",)
    role = snap.get("role", "guest")
    cart = snap.get("cart", {})
    n_items = min(len(cart), 2)
    sub = snap.get("subtotal", 0)
    sub_b = 0 if sub == 0 else (1 if sub < 500 else 2)
    has_book = int(any(PRODUCTS[p]["cat"] == "books" for p in cart if p in PRODUCTS))
    has_watch = int(cart.get("p_watch", 0) >= 2)
    coupon = snap.get("coupon", "")
    ship = snap.get("shipping_method", "standard")
    addr = snap.get("address", "")
    addr_b = 0 if not addr else (2 if "po box" in addr.lower() else 1)
    orders = snap.get("orders", [])
    last_o = orders[-1]["status"] if orders else "none"
    return (page, role, n_items, sub_b, has_book, has_watch, coupon, ship, addr_b, last_o)


def obs_vec(snap, step_i, max_s):
    page = snap.get("page", "error")
    role = snap.get("role", "guest")
    cart = snap.get("cart", {})
    coupon = snap.get("coupon", "")
    ship = snap.get("shipping_method", "standard")
    orders = snap.get("orders", [])
    last_o = orders[-1]["status"] if orders else "none"
    addr = snap.get("address", "")
    v = []
    v.extend(1.0 if page == p else 0.0 for p in PAGES)       # 8
    v.extend(1.0 if role == r else 0.0 for r in ROLES)       # 4
    v.extend(1.0 if coupon == c else 0.0 for c in COUPONS)   # 5
    v.extend(1.0 if ship == s else 0.0 for s in SHIPS)       # 4
    v.extend(1.0 if last_o == o else 0.0 for o in ORD_ST)    # 5
    v.append(min(len(cart) / 4.0, 1.0))                      # 1
    v.append(min(snap.get("subtotal", 0) / 1000.0, 1.0))     # 1
    v.append(1.0 if snap.get("subtotal", 0) >= 500 else 0.0) # 1
    v.append(1.0 if addr else 0.0)                           # 1
    v.append(snap.get("stock_watch", 2) / 2.0)               # 1
    v.append(step_i / max(max_s, 1))                         # 1
    return np.asarray(v, dtype=np.float32)


def legal_mask(snap):
    mask = np.zeros(N_ACTIONS, dtype=bool)
    page = snap.get("page", "error")
    if page == "error":
        mask[ACTION_IDX["nav_home"]] = True
        return mask
    for n in ("nav_home", "nav_cart", "nav_faq"):
        mask[ACTION_IDX[n]] = True
    if snap.get("role", "guest") == "guest":
        mask[ACTION_IDX["nav_login"]] = True
    else:
        mask[ACTION_IDX["logout"]] = True
        mask[ACTION_IDX["nav_orders"]] = True

    if page in ("home", "info", "product"):
        for i, (name, _, _, _) in enumerate(ACTIONS):
            if name.startswith(("info_", "cat_", "search_", "page_", "view_", "add_")):
                mask[i] = True
    elif page == "login":
        for n in ("login_user", "login_vip", "login_staff", "login_bad1", "login_bad2"):
            mask[ACTION_IDX[n]] = True
    elif page == "cart":
        cart = snap.get("cart", {})
        for pid in ("p_laptop", "p_tablet", "p_watch", "p_book", "p_mug", "p_cable"):
            if pid in cart:
                mask[ACTION_IDX[f"inc_{pid}"]] = True
                mask[ACTION_IDX[f"dec_{pid}"]] = True
                mask[ACTION_IDX[f"del_{pid}"]] = True
        if cart:
            for i, (name, _, _, _) in enumerate(ACTIONS):
                if name.startswith("coupon_"):
                    mask[i] = True
            mask[ACTION_IDX["go_checkout"]] = True
    elif page == "checkout":
        for i, (name, _, _, _) in enumerate(ACTIONS):
            if name.startswith(("addr_", "ship_")) or name in ("toggle_gift", "submit_order"):
                mask[i] = True
    elif page == "orders":
        if snap.get("orders"):
            for i, (name, _, _, _) in enumerate(ACTIONS):
                if name.startswith("order_"):
                    mask[i] = True
    return mask


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=96):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, mask=None):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


class ContextualLinUCB:
    """Online Ridge / LinUCB over compact joint (page_role_cart_summary, action_features) -> dim=24."""
    def __init__(self, dim=24, alpha=1.2, l2=1.0):
        self.dim = dim
        self.alpha = alpha
        self.A_inv = np.eye(dim, dtype=np.float64) / l2
        self.b = np.zeros(dim, dtype=np.float64)

    @staticmethod
    def context(obs, act_idx):
        # 14-dim compact state summary (8 page + 1 logged_in + 1 has_cart + 1 sub>=500 + 1 has_coupon + 1 has_addr + 1 has_order)
        # + 10-dim action features = 24 dims
        st = np.array([
            *obs[:8],
            1.0 - obs[8],                # logged_in
            1.0 if obs[26] > 0 else 0.0, # has_cart
            obs[28],                     # sub >= 500
            1.0 - obs[12],               # has_coupon
            obs[29],                     # has_addr
            1.0 - obs[21],               # has_order
        ], dtype=np.float64)
        return np.concatenate([st, ACTION_FEATS_NP[act_idx].astype(np.float64)])

    def select(self, obs, legal_indices, rng):
        theta = self.A_inv @ self.b
        best_a, best_s = legal_indices[0], -1e9
        for a in legal_indices:
            x = self.context(obs, a)
            mu = float(theta @ x)
            ucb = self.alpha * sqrt(max(float(x @ (self.A_inv @ x)), 0.0))
            sc = mu + ucb + rng.uniform(0.0, 1e-4)
            if sc > best_s:
                best_s = sc
                best_a = a
        return best_a

    def update(self, obs, act_idx, reward):
        x = self.context(obs, act_idx)
        Ax = self.A_inv @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv -= np.outer(Ax, Ax) / denom
        self.b += reward * x


def ppo_update(net, opt, batch):
    obs = torch.tensor(np.asarray(batch["obs"]), dtype=torch.float32)
    acts = torch.tensor(batch["acts"], dtype=torch.long)
    masks = torch.tensor(np.asarray(batch["masks"]), dtype=torch.bool)
    old_lp = torch.tensor(batch["logp"], dtype=torch.float32)
    rets = torch.tensor(batch["rets"], dtype=torch.float32)
    advs = torch.tensor(batch["advs"], dtype=torch.float32)
    if len(advs) > 1:
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    for _ in range(4):
        logits, vals = net(obs, masks)
        dist = torch.distributions.Categorical(logits=logits)
        lp = dist.log_prob(acts)
        ratio = torch.exp(lp - old_lp)
        loss = (
            -torch.min(ratio * advs, torch.clamp(ratio, 0.8, 1.2) * advs).mean()
            + 0.5 * F.mse_loss(vals, rets)
            - 0.03 * dist.entropy().mean()
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()


def run_one(method, seed):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    app = create_parametric_sut()
    client = app.test_client()
    oracle = ExternalParametricOracle()
    cov = LineCov()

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

    if method in ("sel_frozen_net", "sel_ppo_blind"):
        net = ActorCritic()
    if method == "sel_ppo_blind":
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        buf = defaultdict(list)
    if method == "sel_ctx_ucb_blind":
        bandit = ContextualLinUCB()

    def unvisited(st):
        return [a for a in legal_map.get(st, ()) if sa_visits[(st, a)] == 0]

    def shortest_to_unvisited(start):
        if unvisited(start):
            return start, []
        q = deque([(start, [])])
        vis = {start}
        while q:
            u, path = q.popleft()
            if len(path) >= 12:
                continue
            for act, ncnt in edges.get(u, {}).items():
                v = ncnt.most_common(1)[0][0]
                if v in vis:
                    continue
                np_path = path + [act]
                if unvisited(v):
                    return v, np_path
                vis.add(v)
                q.append((v, np_path))
        return None, []

    def pick_return():
        cands = [u for u, p in best_path_to.items() if p and len(p) <= 12 and unvisited(u)]
        if not cands:
            cands = [u for u, p in best_path_to.items() if p and len(p) <= 12]
        if not cands:
            return deque()
        by_p = defaultdict(list)
        for u in cands:
            by_p[u[0]].append(u)
        ps = list(by_p.keys())
        pw = [1.0 / sqrt(page_visits[p] + 1.0) for p in ps]
        cp = rng.choices(ps, weights=pw, k=1)[0]
        pc = by_p[cp]
        ws = [((len(unvisited(u)) + 0.5) / sqrt(state_visits[u] + 1.0)) * (1.0 + 0.35 * state_min_depth.get(u, 0)) for u in pc]
        return deque(best_path_to[rng.choices(pc, weights=ws, k=1)[0]])

    def reset_ep():
        resp = client.post("/test/reset")
        oracle.reset()
        sn = resp.get_json()
        st = abstract_state(sn)
        mk = legal_mask(sn)
        ob = obs_vec(sn, 0, MAX_EP_STEPS)
        state_visits[st] += 1
        page_visits[st[0]] += 1
        if st not in legal_map:
            legal_map[st] = [i for i, ok in enumerate(mk) if ok]
        if st not in best_path_to:
            best_path_to[st] = []
            state_min_depth[st] = 0
        return sn, st, mk, ob

    cov.start()
    snap, s, mask, obs = reset_ep()
    ep_step = 0
    ep_path = []
    plan_q = deque()

    for total_step in range(1, TOTAL_STEPS + 1):
        legal = [i for i, ok in enumerate(mask) if ok]
        in_return = False
        logp_val = 0.0
        v_val = 0.0
        eff_mask = mask

        if method == "bfs_graph":
            if not plan_q:
                tgt, pth = shortest_to_unvisited(s)
                if tgt is not None:
                    for pa in pth:
                        plan_q.append((pa, True))
                    plan_q.append((rng.choice(unvisited(tgt)), False))
            if plan_q and mask[plan_q[0][0]]:
                a, in_return = plan_q.popleft()
            else:
                plan_q.clear()
                a = rng.choice(legal)
        else:
            if plan_q and mask[plan_q[0]]:
                a = plan_q.popleft()
                in_return = True
            else:
                plan_q.clear()
                unv = unvisited(s)
                if unv:
                    eff_mask = np.zeros(N_ACTIONS, dtype=bool)
                    for ui in unv:
                        if mask[ui]:
                            eff_mask[ui] = True
                    if not eff_mask.any():
                        eff_mask = mask
                eff_legal = [i for i, ok in enumerate(eff_mask) if ok]

                if method == "sel_uniform":
                    a = rng.choice(eff_legal)
                elif method == "sel_count_greedy":
                    def sc_g(i):
                        cnt = sa_visits[(s, i)]
                        if cnt == 0:
                            return (10.0, rng.random())
                        nxts = edges[s].get(i)
                        if nxts:
                            nxt = nxts.most_common(1)[0][0]
                            return (1.0 / sqrt(state_visits[nxt] + 1) + 0.5 / sqrt(cnt + 1), rng.random())
                        return (1.0 / sqrt(cnt + 1), rng.random())
                    a = max(eff_legal, key=sc_g)
                elif method == "sel_ctx_ucb_blind":
                    a = bandit.select(obs, eff_legal, rng)
                else:
                    with torch.no_grad():
                        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                        m = torch.tensor(eff_mask, dtype=torch.bool).unsqueeze(0)
                        logits, v = net(x, m)
                        dist = torch.distributions.Categorical(logits=logits)
                        at = dist.sample()
                        a = int(at.item())
                        logp_val = float(dist.log_prob(at).item())
                        v_val = float(v.item())

        if in_return:
            return_steps += 1

        prev_lines = len(cov.lines)
        aname, mth, pth, dat = ACTIONS[a]
        resp = client.get(pth) if mth == "GET" else client.post(pth, data=dat)
        ep_step += 1
        snap_next = resp.get_json()
        new_lines = len(cov.lines) - prev_lines
        done = (ep_step >= MAX_EP_STEPS) or (resp.status_code >= 500)
        ep_path.append(a)

        for b in oracle.check(snap, aname, snap_next, resp.status_code):
            if b not in found_bugs:
                found_bugs[b] = total_step
        bug_area += len(found_bugs)

        s_next = abstract_state(snap_next)
        mask_next = legal_mask(snap_next)
        obs_next = obs_vec(snap_next, ep_step, MAX_EP_STEPS)

        is_new_t = (trans_visits[(s, a, s_next)] == 0)
        state_visits[s_next] += 1
        page_visits[s_next[0]] += 1
        sa_visits[(s, a)] += 1
        trans_visits[(s, a, s_next)] += 1
        if s_next not in legal_map:
            legal_map[s_next] = [i for i, ok in enumerate(mask_next) if ok]
        if a not in edges[s]:
            edges[s][a] = Counter()
        edges[s][a][s_next] += 1

        if s_next not in best_path_to or len(ep_path) < len(best_path_to[s_next]):
            best_path_to[s_next] = list(ep_path)
            state_min_depth[s_next] = len(ep_path)

        # STRICT ZERO BUG-LABEL REWARD (r_bug = 0.0 for ALL learning methods!)
        if not in_return and method in ("sel_ppo_blind", "sel_ctx_ucb_blind"):
            r_state = 1.5 / sqrt(state_visits[s_next])
            r_trans = 0.8 / sqrt(trans_visits[(s, a, s_next)])
            r_page = 1.0 / sqrt(page_visits[s_next[0]])
            r_cov = 0.5 * min(new_lines, 5)
            r_noop = -0.3 if (s_next == s and not is_new_t) else 0.0
            reward = r_state + r_trans + r_page + r_cov + r_noop

            if method == "sel_ctx_ucb_blind":
                bandit.update(obs, a, reward)
            else:
                buf["obs"].append(obs)
                buf["acts"].append(a)
                buf["masks"].append(eff_mask)
                buf["logp"].append(logp_val)
                buf["vals"].append(v_val)
                buf["rews"].append(reward)
                buf["dones"].append(float(done))
                if len(buf["rews"]) >= 125:
                    with torch.no_grad():
                        last_v = 0.0 if done else float(net(
                            torch.tensor(obs_next, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(mask_next, dtype=torch.bool).unsqueeze(0),
                        )[1].item())
                    advs = np.zeros(len(buf["rews"]), dtype=np.float32)
                    gae = 0.0
                    for t in reversed(range(len(buf["rews"]))):
                        nxt_v = last_v if t == len(buf["rews"]) - 1 else buf["vals"][t + 1]
                        nt = 1.0 - buf["dones"][t]
                        delta = buf["rews"][t] + 0.95 * nxt_v * nt - buf["vals"][t]
                        gae = delta + 0.95 * 0.95 * nt * gae
                        advs[t] = gae
                    buf["advs"] = advs.tolist()
                    buf["rets"] = (advs + np.asarray(buf["vals"], dtype=np.float32)).tolist()
                    ppo_update(net, opt, buf)
                    buf = defaultdict(list)

        if done:
            snap, s, mask, obs = reset_ep()
            ep_step = 0
            ep_path = []
            plan_q = deque() if method == "bfs_graph" else (pick_return() if rng.random() < 0.75 else deque())
        else:
            snap, s, mask, obs = snap_next, s_next, mask_next, obs_next

    cov.stop()
    return dict(
        method=method,
        seed=seed,
        bugs=len(found_bugs),
        bug_auc=round(bug_area / TOTAL_STEPS, 4),
        lines=len(cov.lines),
        states=len(state_visits),
        sa_pairs=len(sa_visits),
        return_ratio_pct=round(return_steps / TOTAL_STEPS * 100, 2),
        wall_sec=round(time.perf_counter() - t0, 3),
        bugs_found=found_bugs,
    )


def bootstrap_ci(diffs, n_boot=5000, seed=20261218):
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return dict(
        mean=round(mean(diffs), 3),
        ci95_low=round(ms[int(0.025 * n_boot)], 3),
        ci95_high=round(ms[int(0.975 * n_boot)], 3),
        wins=sum(1 for d in diffs if d > 0),
        ties=sum(1 for d in diffs if d == 0),
        losses=sum(1 for d in diffs if d < 0),
    )


def main():
    t0 = time.time()
    print(f"Option B: {N_ACTIONS} actions, 12 multi-step bugs, {len(SEEDS)} seeds x {TOTAL_STEPS} steps (r_bug=0)", flush=True)
    all_runs = {m: [] for m in METHODS}
    for m in METHODS:
        for s in SEEDS:
            all_runs[m].append(run_one(m, s))
        rs = all_runs[m]
        bl = [r["bugs"] for r in rs]
        uniq = len({b for r in rs for b in r["bugs_found"]})
        print(
            f"{m:20s} | bugs={mean(bl):4.2f} [{min(bl)}-{max(bl)}] (union={uniq:2d}/12) | "
            f"AUC={mean(r['bug_auc'] for r in rs):5.3f} | lines={mean(r['lines'] for r in rs):5.1f} | "
            f"ret%={mean(r['return_ratio_pct'] for r in rs):4.1f}% | time={mean(r['wall_sec'] for r in rs):4.2f}s",
            flush=True,
        )

    comps = {}
    for target in ("sel_ppo_blind", "sel_ctx_ucb_blind"):
        for ref in ("bfs_graph", "sel_uniform", "sel_count_greedy", "sel_frozen_net"):
            comps[f"{target}_vs_{ref}"] = dict(
                bugs=bootstrap_ci([a["bugs"] - b["bugs"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
                bug_auc=bootstrap_ci([a["bug_auc"] - b["bug_auc"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
                lines=bootstrap_ci([a["lines"] - b["lines"] for a, b in zip(all_runs[target], all_runs[ref], strict=True)]),
            )
    comps["sel_ctx_ucb_blind_vs_sel_ppo_blind"] = dict(
        bugs=bootstrap_ci([a["bugs"] - b["bugs"] for a, b in zip(all_runs["sel_ctx_ucb_blind"], all_runs["sel_ppo_blind"], strict=True)]),
        bug_auc=bootstrap_ci([a["bug_auc"] - b["bug_auc"] for a, b in zip(all_runs["sel_ctx_ucb_blind"], all_runs["sel_ppo_blind"], strict=True)]),
    )

    print("\n=== Paired 95% CIs (15 independent seeds @ 5,000 steps, r_bug=0) ===")
    for k, v in comps.items():
        db, da = v["bugs"], v["bug_auc"]
        print(
            f"  {k:38s} | bugs={db['mean']:+6.3f} [{db['ci95_low']:+6.3f},{db['ci95_high']:+6.3f}] ({db['wins']}/{db['ties']}/{db['losses']}) | "
            f"AUC={da['mean']:+6.3f} [{da['ci95_low']:+6.3f},{da['ci95_high']:+6.3f}] ({da['wins']}/{da['ties']}/{da['losses']})"
        )

    out = dict(
        n_actions=N_ACTIONS,
        seeds=list(SEEDS),
        total_steps=TOTAL_STEPS,
        elapsed_sec=round(time.time() - t0, 1),
        runs=all_runs,
        comparisons=comps,
    )
    (HERE / "option_b_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_sec']}s -> option_b_results.json")


if __name__ == "__main__":
    main()
