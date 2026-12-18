"""Run the instrumented storefront in Chromium and archive observed controls."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(VARIANTS / "R_Mutation_Confirmation"))
from capture_trials import CARD, CHIP, PRICE, cents, exact_label, launch, local_page, read, save, sync_playwright
from playwright.sync_api import expect

BASE = "http://127.0.0.1:3011/us/en"
FAMILIES = ("catalog", "search", "checkout")
PRODUCTS = (
    ("digital-air-fryer-4l", "Digital Air Fryer 4.2L"),
    ("personal-blender", "Personal Blender 600ml"),
    ("electric-kettle-1-7l", "Electric Kettle 1.7L"),
    ("temperature-control-kettle", "Temperature Control Kettle 1.7L"),
    ("2-slice-toaster", "2-Slice Toaster"),
    ("4-slice-toaster", "4-Slice Toaster"),
    ("drip-coffee-maker", "Drip Coffee Maker 1.5L"),
    ("high-speed-blender", "High Speed Blender 2.0L"),
)
KEYWORDS = ("Kettle", "Toaster", "Blender", "Air Fryer", "Coffee", "Iron", "Vacuum", "Steamer")
FLOORS = (41, 71, 36, 59, 86, 104, 47, 123)
FAULTS = {
    "catalog": (("catalog-empty", "catalog-below-floor"),
                ("catalog-bad-count", "catalog-duplicate", "catalog-no-price")),
    "search": (("search-empty", "search-mismatch"), ("search-wrong-link", "search-price")),
    "checkout": (("summary-missing-row", "summary-wrong-count"),
                 ("summary-double-total", "summary-crossed-amounts", "summary-subtotal-only",
                  "summary-wrong-currency")),
}
FAULT_CHECKS = {
    "catalog-empty": ("nonempty",), "catalog-below-floor": ("under_floor",),
    "catalog-bad-count": ("count_consistent",), "catalog-duplicate": ("unique_links",),
    "catalog-no-price": ("all_prices",), "search-empty": ("nonempty",),
    "search-mismatch": ("all_titles_relevant",), "search-wrong-link": ("first_link_matches",),
    "search-price": ("first_price_matches",), "summary-missing-row": ("both_items_present",),
    "summary-wrong-count": ("quantities_match",), "summary-double-total": ("total_matches",),
    "summary-crossed-amounts": ("line_amounts_match",), "summary-subtotal-only": ("subtotal_matches",),
    "summary-wrong-currency": ("currency_matches",),
}
ORACLE = {
    "catalog": ("nonempty", "filter_visible", "under_floor", "count_consistent", "unique_links", "all_prices"),
    "search": ("nonempty", "query_heading", "all_titles_relevant", "all_prices",
               "first_link_matches", "first_price_matches", "unique_links"),
    "checkout": ("both_items_present", "quantities_match", "line_amounts_match",
                 "subtotal_matches", "total_matches", "currency_matches"),
}


def plan():
    return [dict(id=f"{family}_{i}", family=family, i=i,
                 split="development" if i < 2 else "holdout",
                 floor=FLOORS[i], term=KEYWORDS[i],
                 products=[PRODUCTS[i], PRODUCTS[(i + 5) % len(PRODUCTS)]])
            for family in FAMILIES for i in range(8)]


def manifest():
    return {file.relative_to(VARIANTS).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(VARIANTS.rglob("*"))
            if file.is_file() and HERE not in file.parents and "__pycache__" not in file.parts}


def visit(page, url, fault):
    page.set_extra_http_headers({"x-local-study-fault": fault} if fault else {})
    response = page.goto(url, wait_until="domcontentloaded", timeout=90000)
    assert response is not None and response.status == 200, (response.status if response else None)


def listing(page, job, fault):
    family = job["family"]
    query = f"price_min={job['floor']}" if family == "catalog" else f"q={quote(job['term'])}"
    visit(page, BASE + "/products?" + query, fault)
    cards = page.locator(CARD)
    empty = page.get_by_text("No products found", exact=True)
    cards.first.or_(empty).first.wait_for(timeout=30000)
    rows = cards.evaluate_all("""(rows, price) => rows.map(row => [
      row.querySelector('h3').innerText, new URL(row.href).pathname, row.querySelector(price)?.innerText ?? null
    ])""", PRICE)
    result = dict(nonempty=bool(rows), all_prices=bool(rows) and all(row[2] for row in rows),
                  unique_links=len({row[1] for row in rows}) == len(rows))
    if family == "catalog":
        label = page.locator("main").get_by_text(re.compile(r"^\d+ products?$")).first
        count = int(label.inner_text(timeout=12000).split()[0])
        result.update(filter_visible=page.get_by_role("button", name=CHIP).is_visible(),
                      under_floor=all(cents(row[2]) >= job["floor"]*100 for row in rows if row[2]),
                      count_consistent=count >= len(rows) and bool(count) == bool(rows))
    else:
        result.update(query_heading=job["term"].lower() in page.locator("main h1").inner_text().lower(),
                      all_titles_relevant=bool(rows) and all(job["term"].lower() in row[0].lower() for row in rows),
                      first_link_matches=False, first_price_matches=False)
        if rows:
            title, path, listed = rows[0]
            assert path.startswith("/us/en/products/")
            page.set_extra_http_headers({})
            response = page.goto("http://127.0.0.1:3011" + path,
                                 wait_until="domcontentloaded", timeout=75000)
            if response and response.ok:
                heading = page.locator("main h1")
                if heading.count():
                    result["first_link_matches"] = heading.inner_text().strip() == title.strip()
                    price = page.locator("main span.text-3xl.font-bold").first
                    result["first_price_matches"] = bool(listed and price.count() and
                                                         cents(listed) == cents(price.inner_text()))
    return result


def start_cart(page, job):
    prices = {}
    for slug, name in job["products"]:
        visit(page, BASE + "/products/" + slug, "")
        prices[name] = cents(page.locator("main span.text-3xl.font-bold").first.inner_text())
        page.get_by_role("button", name="Add to Cart", exact=True).first.click(timeout=16000)
        page.get_by_role("dialog").get_by_role("button", name=f"Remove {name}", exact=True).wait_for(timeout=20000)
    page.get_by_role("dialog").get_by_role("link", name="Checkout", exact=True).click(timeout=15000)
    page.wait_for_url(re.compile(r"/checkout/[^/?]+"), timeout=45000)
    return page.url, prices


def checkout(page, url, prices, fault):
    visit(page, url, fault)
    subtotal = exact_label(page, "Subtotal").locator("..").locator("span").last
    total_row = exact_label(page, "Total").locator("..")
    total = total_row.locator("span.font-bold").last
    expect(total).to_be_visible(timeout=25000)
    names = [(page.locator("p").get_by_text(name, exact=True).last.locator("../.."), amount)
             for name, amount in prices.items()]
    present = [(line, amount) for line, amount in names if line.is_visible()]
    both = len(present) == len(names)
    return dict(both_items_present=both,
                quantities_match=both and all(int(line.locator(".rounded-full").inner_text()) == 1
                                              for line, _ in present),
                line_amounts_match=both and all(cents(line.locator(":scope > div").last.inner_text()) == amount
                                               for line, amount in present),
                subtotal_matches=cents(subtotal.inner_text()) == sum(prices.values()),
                total_matches=cents(total.inner_text()) == sum(prices.values()),
                currency_matches=total_row.get_by_text("USD", exact=True).is_visible())


def collect(page, job):
    cases = FAULTS[job["family"]][job["split"] == "holdout"]
    if job["family"] == "checkout":
        url, prices = start_cart(page, job)
        def observe(fault):
            return checkout(page, url, prices, fault)
    else:
        def observe(fault):
            return listing(page, job, fault)
    control = observe("")
    assert set(control) == set(ORACLE[job["family"]]), control
    if not all(control.values()):
        raise ValueError(f"Unhealthy control: {control!r}")
    results = {}
    for fault in cases:
        measured = observe(fault)
        if not all(not measured[field] for field in FAULT_CHECKS[fault]):
            raise ValueError(f"{fault} did not reach its required observable: {measured!r}")
        results[fault] = measured
    after = observe("")
    assert after == control
    return dict(job=job, control=control, mutants=results, restoration=after)


def worker(jobs):
    with sync_playwright() as engine:
        browser = launch(engine)
        for job in jobs:
            destination = HERE / "observations" / f"{job['id']}.json"
            if destination.exists():
                assert read(destination)["job"] == job
                continue
            for attempt in range(2):
                page = local_page(browser)
                try:
                    result = collect(page, job)
                    save(destination, result | dict(chromium=browser.version))
                    print(job["id"], len(result["mutants"]), "confirmed", flush=True)
                    break
                except Exception as error:
                    print(job["id"], type(error).__name__, str(error).splitlines()[0], flush=True)
                    if attempt:
                        save(HERE / "attempt_errors" / f"{job['id']}.json", dict(job=job, error_type=type(error).__name__))
                finally:
                    page.context.close()
        browser.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE / "plan.json").exists()
        save(HERE / "prior_sha256.json", manifest())
        save(HERE / "plan.json", plan())
    elif mode == "verify":
        before, after = read(HERE / "prior_sha256.json"), manifest()
        assert all(after.get(key) == digest for key, digest in before.items())
        print(len(before), "historical files verified")
    elif mode == "capture":
        jobs = read(HERE / "plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, (jobs[i::4] for i in range(4))))
