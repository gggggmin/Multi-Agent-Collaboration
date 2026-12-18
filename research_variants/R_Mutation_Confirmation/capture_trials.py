"""Capture paired Spree workflows with no submitted checkout orders."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
Q = VARIANTS / "Q_Three_Approaches"
sys.path.insert(0, str(Q))
from capture import add_product, launch, local_page, navigate, read, save, sync_playwright
from playwright.sync_api import expect

PRODUCTS = (
    ("digital-air-fryer-4l", "Digital Air Fryer 4.2L"),
    ("personal-blender", "Personal Blender 600ml"),
    ("electric-kettle-1-7l", "Electric Kettle 1.7L"),
    ("temperature-control-kettle", "Temperature Control Kettle"),
    ("2-slice-toaster", "2-Slice Toaster"),
    ("4-slice-toaster", "4-Slice Toaster"),
    ("drip-coffee-maker", "Drip Coffee Maker 1.5L"),
    ("high-speed-blender", "High Speed Blender 2.0L"),
)
BANDS = ((32, 78), (71, 131), (34, 86), (58, 138), (83, 144), (100, 225), (42, 119), (118, 259))
FAMILIES = ("price_filter", "clear_filter", "checkout_summary", "invalid_coupon")
CARD = 'main a[href*="/products/"]:has(h3)'
PRICE = 'span.font-semibold'
CHIP = re.compile(r"^Clear Price:")


def plan():
    return [dict(id=f"{family}_{i}", family=family, index=i, seed=410 + i % 6,
                 split="development" if i < 2 else "holdout", band=BANDS[i],
                 products=[PRODUCTS[i], PRODUCTS[(i + 3) % len(PRODUCTS)]],
                 coupon=f"RESEARCH-INVALID-613758-{i}")
            for family in FAMILIES for i in range(8)]


def floor_plan():
    return [job | dict(family="price_floor", id=f"price_floor_{job['index']}")
            for job in plan() if job["family"] == "price_filter"]


def manifest():
    return {file.relative_to(VARIANTS).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(VARIANTS.rglob("*"))
            if file.is_file() and HERE not in file.parents and "__pycache__" not in file.parts}


def cents(text):
    return int(Decimal(text.strip().removeprefix("$").replace(",", "")) * 100)


def inventory(page):
    cards = page.locator(CARD)
    cards.first.wait_for(timeout=12000)
    rows = cards.evaluate_all("""(rows, price) => rows.map(row => ({
      path: new URL(row.href).pathname,
      price: row.querySelector(price)?.innerText
    }))""", PRICE)
    assert rows and all(row["price"] for row in rows)
    return {row["path"]: cents(row["price"]) for row in rows}


def listing(page, job):
    navigate(page, "/products")
    before = inventory(page)
    lo, hi = job["band"]
    query = f"/products?price_min={lo}"
    if job["family"] != "price_floor":
        query += f"&price_max={hi}"
    navigate(page, query)
    chip = page.get_by_role("button", name=CHIP)
    expect(chip).to_be_visible(timeout=15000)
    filtered = inventory(page)
    references = dict(min_allowed=lo*100, max_allowed=hi*100, original_count=len(before))
    if job["family"] in ("price_filter", "price_floor"):
        prices = list(filtered.values())
        after = dict(
            price_chip=chip.is_visible(), below_min=sum(price < lo*100 for price in prices),
            above_max=sum(price > hi*100 for price in prices), result_count=len(prices),
            min_price=min(prices), max_price=max(prices)
        )
        oracle = dict(price_chip=True, below_min=0, above_max=0)
        assert after["result_count"] > 0
        if job["family"] == "price_floor":
            after = {key: after[key] for key in ("price_chip", "below_min", "result_count", "min_price")}
            oracle = dict(price_chip=True, below_min=0)
            references.pop("max_allowed")
    else:
        chip.click()
        page.wait_for_url(re.compile(r"/products$"), timeout=15000)
        expect(chip).to_have_count(0, timeout=13000)
        expect(page.locator(CARD)).to_have_count(len(before), timeout=13000)
        cleared = inventory(page)
        # Compare the first rendered listing page with its own pre-filter control.
        after = dict(price_chip=chip.is_visible(), result_count=len(cleared),
                     missing_original=len(before.keys() - cleared.keys()),
                     unexpected_items=len(cleared.keys() - before.keys()),
                     prices_changed=sum(before[k] != cleared[k] for k in before.keys() & cleared.keys()))
        oracle = dict(price_chip=False, result_count=len(before), missing_original=0,
                      unexpected_items=0, prices_changed=0)
    return dict(after=after, oracle=oracle, refs=references,
                source=dict(original=before, filtered=filtered))


def exact_label(page, text):
    return page.get_by_text(text, exact=True).last


def checkout(page, job):
    products = [(slug, "Temperature Control Kettle 1.7L" if slug == "temperature-control-kettle" else name)
                for slug, name in job["products"]]
    prices = [add_product(page, product) for product in products]
    drawer = page.get_by_role("dialog")
    drawer.get_by_role("link", name="Checkout", exact=True).click(timeout=14000)
    page.wait_for_url(re.compile(r"/checkout/[^/?]+"), timeout=25000)
    subtotal = exact_label(page, "Subtotal").locator("..").locator("span").last
    total = exact_label(page, "Total").locator("..").locator("span.font-bold").last
    expect(total).to_be_visible(timeout=18000)
    if job["family"] == "checkout_summary":
        lines = [page.locator("p").get_by_text(product[1], exact=True).last.locator("../..")
                 for product in products]
        for line in lines:
            expect(line).to_be_visible(timeout=10000)
        after = dict(target_present=lines[0].is_visible(), other_present=lines[1].is_visible(),
                     target_qty=int(lines[0].locator(".rounded-full").inner_text()),
                     target_line_cents=cents(lines[0].locator(":scope > div").last.inner_text()),
                     subtotal_cents=cents(subtotal.inner_text()), total_cents=cents(total.inner_text()))
        oracle = dict(target_present=True, other_present=True, target_qty=1, target_line_cents=prices[0],
                      subtotal_cents=sum(prices), total_cents=sum(prices))
        refs = dict(target_unit_cents=prices[0], expected_qty=1, expected_subtotal=sum(prices))
    else:
        starting_total = cents(total.inner_text())
        coupon = page.get_by_role("textbox", name=re.compile("discount|coupon", re.I)).last
        coupon.fill(job["coupon"])
        page.get_by_role("button", name="Apply", exact=True).last.click(timeout=10000)
        expect(coupon).to_have_attribute("aria-invalid", "true", timeout=15000)
        error = coupon.locator("../..").locator("p.text-red-600")
        expect(error).to_be_visible(timeout=10000)
        after = dict(error_shown=error.is_visible(), invalid_control=coupon.get_attribute("aria-invalid") == "true",
                     applied_code=page.get_by_role("button", name=re.compile("Remove coupon", re.I)).count() > 0,
                     discount_shown=exact_label(page, "Discount").is_visible(),
                     subtotal_cents=cents(subtotal.inner_text()), total_cents=cents(total.inner_text()))
        oracle = dict(error_shown=True, invalid_control=True, applied_code=False,
                      discount_shown=False, subtotal_cents=sum(prices), total_cents=starting_total)
        refs = dict(expected_subtotal=sum(prices), unchanged_total=starting_total)
    return dict(after=after, oracle=oracle, refs=refs, source=dict(prices=prices))


def worker(jobs):
    with sync_playwright() as engine:
        browser = launch(engine)
        for job in jobs:
            path = HERE / "observations" / f"{job['id']}.json"
            if path.exists():
                assert read(path)["job"] == job
                continue
            last_error = None
            for _ in range(3):
                page = local_page(browser)
                try:
                    result = (listing if job["family"] in (*FAMILIES[:2], "price_floor") else checkout)(page, job)
                    mismatches = {key: [wanted, result["after"][key]]
                                  for key, wanted in result["oracle"].items()
                                  if result["after"][key] != wanted}
                    result.update(job=job, chromium=browser.version, mismatches=mismatches)
                    save(path, result)
                    print(job["id"], mismatches, flush=True)
                    break
                except Exception as error:
                    last_error = error
                    print(job["id"], type(error).__name__, str(error).splitlines()[0], flush=True)
                finally:
                    page.context.close()
            else:
                print(f"{job['id']} unavailable: {str(last_error)[:340]}", flush=True)
        browser.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE / "plan.json").exists()
        save(HERE / "prior_sha256.json", manifest())
        save(HERE / "plan.json", plan())
    elif mode == "verify":
        previous, current = read(HERE / "prior_sha256.json"), manifest()
        assert all(current.get(key) == digest for key, digest in previous.items())
        print(len(previous), "previous files verified")
    elif mode == "capture":
        jobs = read(HERE / "plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, (jobs[i::4] for i in range(4))))
    elif mode == "floor":
        jobs = floor_plan()
        save(HERE / "floor_plan.json", jobs)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, (jobs[i::4] for i in range(4))))
