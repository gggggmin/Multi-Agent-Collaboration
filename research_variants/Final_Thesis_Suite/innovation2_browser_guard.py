"""Chapter 4 (Innovation 2): Multi-Granularity Counterfactual Intent Guard in Chromium.

Compares three acceptance guards on 8 Flask product pages x 6 candidate repair
assertions = 48 candidates, evaluated on strictly held-out unseen page mutations:
  1. green_only             : only checks that the candidate passes on the normal page
  2. coarse_guard (old A)   : checks normal page + coarse name & +100 price mutations
  3. multi_granularity_guard: adds fine-grained boundary mutations (name prefix wrap
                              + +0.50 decimal perturbation) that are strictly disjoint
                              from the held-out evaluation mutations (+' X', +0.01).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "target_app"))

from app import PRODUCTS, app  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402


def intent_guard(candidate, probes) -> bool:
    return all(candidate(page) == expected for page, expected in probes)


def build_candidates(name: str, price: str):
    def fields(page):
        return (
            page.locator(".card h3").first.inner_text(),
            page.locator(".card p").nth(1).inner_text(),
        )

    return {
        "exact": lambda p: fields(p) == (name, price),
        "numeric": lambda p: fields(p)[0] == name and float(fields(p)[1][1:]) == float(price[1:]),
        "visible_only": lambda p: p.locator(".card").first.is_visible(),
        "name_only": lambda p: fields(p)[0] == name,
        "price_only": lambda p: fields(p)[1] == price,
        "rounded_down": lambda p: (
            fields(p)[0] == name and fields(p)[1].split(".")[0] == price.split(".")[0]
        ),
    }


def run_browser_guard():
    cache = Path.home() / "AppData/Local/ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache))

    rows = []
    with app.test_client() as client, sync_playwright() as engine:
        browser = engine.chromium.launch(headless=True)
        ctx = browser.new_context()
        ctx.route("**/*", lambda route: route.abort())
        # 0: clean
        # 1: coarse name, 2: coarse price (+100)
        # 3: fine name ('[' + name + ']'), 4: fine price (+0.50, same integer part)
        # 5: held-out name (name + ' X'), 6: held-out price (+0.01)
        pages = [ctx.new_page() for _ in range(7)]

        for prod in PRODUCTS.values():
            resp = client.get("/", query_string={"keyword": prod.name})
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            price = f"¥{prod.price:.2f}"
            for page in pages:
                page.set_content(html)
                assert page.locator(".card h3").count() == 1

            def mutate(idx: int, selector: str, text: str):
                pages[idx].locator(selector).first.evaluate("(e,v)=>e.textContent=v", text)

            # Guard probes (coarse)
            mutate(1, ".card h3", "different product")
            mutate(2, ".card p:nth-of-type(2)", f"¥{prod.price + 100:.2f}")
            # Guard probes (fine-grained boundary, disjoint from held-out)
            mutate(3, ".card h3", f"[{prod.name}]")
            mutate(4, ".card p:nth-of-type(2)", f"¥{prod.price + 0.50:.2f}")
            # Strictly held-out evaluation mutations (never used to accept/reject)
            mutate(5, ".card h3", prod.name + " X")
            mutate(6, ".card p:nth-of-type(2)", f"¥{prod.price + 0.01:.2f}")

            for label, cand in build_candidates(prod.name, price).items():
                green = bool(cand(pages[0]))
                coarse = intent_guard(cand, zip(pages[:3], [True, False, False]))
                multi = intent_guard(cand, zip(pages[:5], [True, False, False, False, False]))
                caught_heldout = [not bool(cand(pages[5])), not bool(cand(pages[6]))]
                rows.append(
                    {
                        "product": prod.id,
                        "patch": label,
                        "green_only": green,
                        "coarse_guard": coarse,
                        "multi_granularity_guard": multi,
                        "caught_heldout": caught_heldout,
                    }
                )
        version = browser.version
        browser.close()

    summary = {}
    for key in ("green_only", "coarse_guard", "multi_granularity_guard"):
        chosen = [r for r in rows if r[key]]
        n_chosen = len(chosen)
        n_full = sum(all(r["caught_heldout"]) for r in chosen)
        n_mut = sum(sum(r["caught_heldout"]) for r in chosen)
        n_opp = n_chosen * 2
        summary[key] = {
            "accepted": n_chosen,
            "fully_effective": n_full,
            "precision_pct": round(n_full / max(n_chosen, 1) * 100.0, 2),
            "mutations_detected": n_mut,
            "mutation_opportunities": n_opp,
            "mutation_score_pct": round(n_mut / max(n_opp, 1) * 100.0, 2),
        }
        print(
            f"[BrowserGuard] {key:24s} | accepted={n_chosen:2d}/48 | fully_effective={n_full:2d} "
            f"({summary[key]['precision_pct']:6.2f}%) | heldout_detected={n_mut:2d}/{n_opp:2d} "
            f"({summary[key]['mutation_score_pct']:6.2f}%)",
            flush=True,
        )

    out_dir = Path(__file__).resolve().parent / "study_inno2"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "browser_guard_results.json").write_text(
        json.dumps({"browser": version, "summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    run_browser_guard()
