"""Z5 Long-Budget Real Spree Confirmation (5 independent deep faults, 80 ops, 6 seeds x 5 methods)."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(VARIANTS / "Z4_Adaptive_Exploration"))

import spree_eval as z4_spree  # noqa: E402
from adaptive import explore  # noqa: E402

# Point Z4's SpreeEnvironment cleanly to Z5's isolated port 3017 (without touching Z4 files)
PORT = 3017
z4_spree.BASE = f"http://127.0.0.1:{PORT}/us/en"
ACTIONS = z4_spree.ACTIONS
AIDX = z4_spree.AIDX
PRODUCTS = z4_spree.PRODUCTS

SEEDS = (9501, 9502, 9503, 9504, 9505, 9506)
METHODS = ("bfs", "count", "count_adaptive", "z3", "no_window")
BUDGET = 80
EPISODE_STEPS = 25


class Z5SpreeWorkload(z4_spree.SpreeEnvironment):
    def __init__(self, seed):
        super().__init__()
        rng = random.Random(seed)
        self.initial_products = rng.sample(list(range(len(PRODUCTS))), 2 + seed % 2)
        self.setup_operations = 0
        self.composite_operations = 0
        self.setup_failures = 0
        for i in range(len(PRODUCTS)):
            row = self.action_features[AIDX["visit:" + str(i)]]
            row[:] = 0
            row[4] = 1
            row[-1] = i / len(PRODUCTS)

    def post_click(self, locator):
        self.page.locator('[data-z4-provider-ready="1"][data-z4-provider-updating="0"]').wait_for(state="attached")
        with self.page.expect_response(
            lambda r: r.request.method == "POST" and urlsplit(r.url).port == PORT, timeout=15000
        ) as info:
            locator.click()
        if not info.value.ok:
            raise RuntimeError("Spree operation HTTP " + str(info.value.status))
        self.page.locator('[data-z4-provider-updating="0"]').wait_for(state="attached", timeout=18000)
        self.page.wait_for_timeout(200)

    def _raw_step(self, s, action):
        """Override only defect classification for Z5's 5 mutually-disjoint deep cart faults."""
        name = ACTIONS[action][0]
        self.ops += 1
        nxt = dict(s)
        defects = []
        try:
            if name == "catalog" or name.startswith("search:"):
                from urllib.parse import quote
                self.goto("/products" + ("?q=" + quote(name.split(":", 1)[1]) if name.startswith("search:") else ""))
                nxt.update(page="catalog", product=-1)
            elif name.startswith("visit:"):
                i = int(name.split(":")[1])
                self.goto("/products/" + PRODUCTS[i][0])
                self.page.get_by_role("button", name="Add to Cart", exact=True).first.wait_for(timeout=20000)
                nxt.update(page="product", product=i)
            elif name == "add":
                self.post_click(self.page.get_by_role("button", name="Add to Cart", exact=True).first)
                self.page.get_by_role("dialog").get_by_role(
                    "button", name="Remove " + PRODUCTS[s["product"]][1], exact=True
                ).wait_for(timeout=15000)
                nxt["rows"] = self.drawer_rows()
                nxt["subtotal"] = None
            elif name == "checkout":
                self.page.get_by_role("link", name="Proceed to Checkout").click()
                self.page.wait_for_url("**/checkout/**", timeout=20000)
                nxt.update(page="checkout", product=-1)
            else:
                if name == "cart":
                    self.goto("/cart")
                    nxt.update(page="cart", product=-1)
                else:
                    op, idx = name.split(":")
                    i = int(idx)
                    row = self.page.locator("main div.p-6.flex").filter(
                        has=self.page.get_by_role("button", name="Remove " + PRODUCTS[i][1], exact=True)
                    )
                    button = {"inc": "Increase quantity", "dec": "Decrease quantity", "remove": "Remove " + PRODUCTS[i][1]}[op]
                    self.post_click(row.get_by_role("button", name=button, exact=True))
                observed, subtotal, expected_subtotal = self.cart_rows()
                if subtotal != expected_subtotal:
                    defects.append("subtotal_drift_deep")
                if name != "cart":
                    expected = dict(s["rows"])
                    if op == "remove":
                        expected.pop(i)
                        if expected != observed:
                            defects.append("wrong_item_removed_deep")
                    elif op == "inc":
                        expected[i] += 1
                        if expected != observed:
                            defects.append("increment_double_jump")
                    elif op == "dec":
                        old_q = s["rows"][i]
                        expected[i] = old_q - 1
                        if expected != observed:
                            obs_q = observed.get(i, 0)
                            if obs_q == old_q:
                                defects.append("decrement_noop_deep")
                            elif obs_q == old_q - 2:
                                defects.append("decrement_double_drop")
                            else:
                                defects.append("decrement_other_anomaly")
                nxt.update(rows=observed, subtotal=subtotal)
            return nxt, False, defects, 0
        except Exception as e:
            self.errors.append(dict(step=self.ops, action=name, reason=str(e)[:350]))
            return dict(page="error", product=-1, rows={}), True, [], 0

    def reset(self):
        for _attempt in range(2):
            state = super().reset()
            failed = False
            for i in self.initial_products:
                for action in (AIDX["visit:" + str(i)], AIDX["add"]):
                    self.setup_operations += 1
                    state, terminal, _, _ = self._raw_step(state, action)
                    if terminal:
                        failed = True
                        break
                if failed:
                    break
            if not failed:
                self.setup_operations += 1
                state, terminal, _, _ = self._raw_step(state, AIDX["cart"])
                if not terminal and state["rows"] == {i: 1 for i in self.initial_products}:
                    return state
            self.setup_failures += 1
        raise RuntimeError("Could not establish verified starting cart: " + str(self.initial_products))

    def legal(self, s):
        rows = s["rows"]
        actions = [AIDX["cart"]]
        for i, q in rows.items():
            if q < 4:
                actions.append(AIDX["inc:" + str(i)])
            if q > 1:
                actions.append(AIDX["dec:" + str(i)])
            actions.append(AIDX["remove:" + str(i)])
        if len(rows) < 4:
            actions.extend(AIDX["visit:" + str(i)] for i in range(len(PRODUCTS)) if i not in rows)
        return actions

    def step(self, s, action):
        name = ACTIONS[action][0]
        if name.startswith("visit:"):
            self.composite_operations += 1
            for child in (action, AIDX["add"], AIDX["cart"]):
                s, terminal, bugs, lines = self._raw_step(s, child)
                if terminal:
                    return s, terminal, [], 0
            return s, False, bugs, lines
        return self._raw_step(s, action)


def smoke():
    env = Z5SpreeWorkload(9501)
    env.start()
    try:
        # 1) Test decrement_double_drop (2 items, qty=3 -> dec drops by 2)
        env.initial_products = [0, 1]
        s = env.reset()
        found = set()
        for name in ("inc:0", "inc:0", "dec:0"):
            s, term, bugs, _ = env.step(s, AIDX[name])
            found.update(bugs)
            print("[smoke1]", name, s["rows"], bugs, flush=True)
            assert not term, env.errors[-1]

        # 2) Test 3-item deep faults: increment_double_jump, subtotal_drift_deep, decrement_noop_deep, wrong_item_removed_deep
        env.initial_products = [0, 1, 2]
        s = env.reset()
        for name in ("inc:0", "inc:0", "inc:1", "dec:0", "remove:0"):
            s, term, bugs, _ = env.step(s, AIDX[name])
            found.update(bugs)
            print("[smoke2]", name, s["rows"], bugs, flush=True)
            assert not term, env.errors[-1]

        expected = {
            "wrong_item_removed_deep",
            "decrement_noop_deep",
            "decrement_double_drop",
            "increment_double_jump",
            "subtotal_drift_deep",
        }
        print("SMOKE ALL FOUND:", sorted(found), flush=True)
        assert found == expected, f"Expected {expected}, got {found}"
    finally:
        env.close()


def run_job(args):
    m, seed = args
    env = Z5SpreeWorkload(seed)
    r = explore(env, m, seed, BUDGET, episode_steps=EPISODE_STEPS)
    r.update(
        profile="spree_z5_long_budget",
        initial_products=env.initial_products,
        errors=env.errors,
        setup_operations=env.setup_operations,
        setup_failures=env.setup_failures,
        composite_operations=env.composite_operations,
        primitive_workflows=env.ops,
    )
    return r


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


def summarize():
    path = HERE / "spree_z5_runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_m = {m: sorted([r for r in rows if r["method"] == m], key=lambda x: x["seed"]) for m in METHODS}
    summary = {}
    print(f"\n=== Z5 Real Spree Summary ({len(rows)}/{len(SEEDS)*len(METHODS)} runs, budget={BUDGET} ops, 5 faults) ===")
    for m in METHODS:
        rs = by_m[m]
        if not rs:
            continue
        uniq = len({b for r in rs for b in r["bugs_found"]})
        summary[m] = dict(
            n=len(rs),
            auc=round(mean(r["bug_auc"] for r in rs), 3),
            bugs=round(mean(r["bugs"] for r in rs), 2),
            union=uniq,
            return_pct=round(mean(r["return_steps"] / BUDGET * 100 for r in rs), 1),
            wall_sec=round(mean(r["wall_sec"] for r in rs), 1),
            primitive_ops=round(mean(r["primitive_workflows"] for r in rs), 1),
            errors=sum(len(r["errors"]) for r in rs),
        )
        s = summary[m]
        print(
            f"  {m:16s} | n={s['n']} | AUC={s['auc']:5.3f} | bugs={s['bugs']:4.2f}/5 (union={s['union']}/5) | "
            f"ret%={s['return_pct']:4.1f}% | time={s['wall_sec']:5.1f}s | errs={s['errors']}"
        )

    comps = {}
    if all(len(by_m[m]) == len(SEEDS) for m in METHODS):
        print("\n=== Paired 95% CIs (no_window vs baselines, 6 independent seeds) ===")
        for ref in ("bfs", "count", "count_adaptive", "z3"):
            d_auc = [a["bug_auc"] - b["bug_auc"] for a, b in zip(by_m["no_window"], by_m[ref], strict=True)]
            d_bug = [a["bugs"] - b["bugs"] for a, b in zip(by_m["no_window"], by_m[ref], strict=True)]
            d_t = [a["wall_sec"] - b["wall_sec"] for a, b in zip(by_m["no_window"], by_m[ref], strict=True)]
            comps[f"no_window_vs_{ref}"] = dict(
                auc=bootstrap_ci(d_auc),
                bugs=bootstrap_ci(d_bug),
                wall_sec=bootstrap_ci(d_t),
            )
            ca, cb = comps[f"no_window_vs_{ref}"]["auc"], comps[f"no_window_vs_{ref}"]["bugs"]
            print(
                f"  vs {ref:15s} | AUC={ca['mean']:+6.3f} [{ca['ci95_low']:+6.3f},{ca['ci95_high']:+6.3f}] ({ca['wins']}/{ca['ties']}/{ca['losses']}) | "
                f"bugs={cb['mean']:+5.2f} [{cb['ci95_low']:+5.2f},{cb['ci95_high']:+5.2f}] ({cb['wins']}/{cb['ties']}/{cb['losses']})"
            )

    (HERE / "summary.json").write_text(json.dumps(dict(methods=summary, comparisons=comps), indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()

    if args.smoke:
        smoke()
        return
    if args.freeze:
        sealed = {
            f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            for f in ("protocol.md", "spree_store_z5.py", "spree_z5_eval.py", "spree_source_hashes.json")
        }
        (HERE / "frozen_z5.json").write_text(json.dumps(sealed, indent=2), encoding="utf-8")
        print("Frozen Z5 scripts -> frozen_z5.json")
        return
    if args.summarize:
        summarize()
        return

    for f, digest in json.loads((HERE / "frozen_z5.json").read_text(encoding="utf-8")).items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == digest, f"Modified after freeze: {f}"

    path = HERE / "spree_z5_runs.jsonl"
    existing = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
    done = {(r["method"], r["seed"]) for r in existing}
    jobs = [(m, s) for s in SEEDS for m in METHODS if (m, s) not in done]
    print(f"Running {len(jobs)} remaining Z5 Spree jobs ({len(done)} already done) with {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, path.open("a", encoding="utf-8") as out:
        futures = [pool.submit(run_job, t) for t in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"{i:2d}/{len(jobs)} {r['method']:15s} {r['seed']} AUC={r['bug_auc']:.3f} "
                f"bugs={r['bugs']}/5 ret={r['return_steps']/BUDGET*100:.1f}% errs={len(r['errors'])} time={r['wall_sec']:.1f}s",
                flush=True,
            )
    summarize()


if __name__ == "__main__":
    main()
