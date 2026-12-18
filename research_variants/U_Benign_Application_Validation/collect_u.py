"""Measure benign and faulty application variants in Chromium."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "S_Application_Mutations"))
import measure_store as prior
from capture import add_product
from playwright.sync_api import expect

BASE = "http://127.0.0.1:3012/us/en"
BENIGN = {
    "catalog": ("benign-catalog-subset", "benign-catalog-reprice"),
    "search": ("benign-search-subset", "benign-search-spaces"),
    "checkout": ("benign-summary-reorder", "benign-summary-format"),
}
HOLDOUT = {
    "catalog": ("catalog-bad-count", "catalog-duplicate", "catalog-no-price", "catalog-joint-empty"),
    "search": ("search-wrong-link", "search-price", "search-joint-card"),
    "checkout": ("summary-double-total", "summary-crossed-amounts", "summary-subtotal-only",
                 "summary-wrong-currency", "summary-joint-totals"),
}


def money(text):
    return int(Decimal(text.strip().removeprefix("USD").strip().removeprefix("$").replace(",", "")) * 100)


def listing(page, job, fault):
    family = job["family"]
    query = f"price_min={job['floor']}" if family == "catalog" else f"q={quote(job['term'])}"
    prior.visit(page, BASE + "/products?" + query, fault)
    cards = page.locator(prior.CARD)
    cards.first.or_(page.get_by_text("No products found", exact=True)).first.wait_for(timeout=30000)
    rows = cards.evaluate_all("""(rows, price) => rows.map(a => {
      const title = a.querySelector('h3');
      return { title: title.innerText, titleRaw: title.textContent,
               path: new URL(a.href).pathname, price: a.querySelector(price)?.innerText ?? null };
    })""", prior.PRICE)
    obs = dict(visible_count=len(rows), missing_prices=sum(row["price"] is None for row in rows),
               duplicate_links=len(rows) - len({row["path"] for row in rows}))
    refs = dict(visible_count=len(rows))
    if family == "catalog":
        count = page.locator("main").get_by_text(re.compile(r"^\d+ products?$")).first
        obs.update(reported_count=int(count.inner_text(timeout=12000).split()[0]),
                   filter_visible=page.get_by_role("button", name=prior.CHIP).is_visible(),
                   minimum_price=min((money(row["price"]) for row in rows if row["price"]), default=0))
        refs["floor_cents"] = job["floor"] * 100
        info = dict(card_count=len(rows), first_price=rows[0]["price"] if rows else None)
    else:
        heading = page.locator("main h1").inner_text()
        obs.update(heading_mentions_query=job["term"].casefold() in heading.casefold(),
                   irrelevant_titles=sum(job["term"].casefold() not in row["title"].casefold() for row in rows),
                   first_link_ok=False, first_listed_price=0)
        refs["detail_price"] = -1
        info = dict(first_title_raw=rows[0]["titleRaw"] if rows else None)
        if rows:
            card = rows[0]
            obs["first_listed_price"] = money(card["price"]) if card["price"] else 0
            assert card["path"].startswith("/us/en/products/")
            page.set_extra_http_headers({})
            response = page.goto("http://127.0.0.1:3012" + card["path"], wait_until="domcontentloaded", timeout=75000)
            if response and response.ok:
                title = page.locator("main h1")
                if title.count():
                    obs["first_link_ok"] = title.inner_text().split() == card["title"].split()
                    price = page.locator("main span.text-3xl.font-bold").first
                    if price.count():
                        refs["detail_price"] = money(price.inner_text())
    return dict(obs=obs, refs=refs, changes=info)


def checkout_input(page, job):
    prices = {name: add_product(page, (slug, name)) for slug, name in job["products"]}
    page.get_by_role("dialog").get_by_role("link", name="Checkout", exact=True).click(timeout=16000)
    page.wait_for_url(re.compile(r"/checkout/[^/?]+"), timeout=30000)
    return BASE.rsplit("/us/", 1)[0] + urlsplit(page.url).path, prices


def checkout(page, url, prices, fault):
    prior.visit(page, url, fault)
    total_row = prior.exact_label(page, "Total").locator("..")
    total = total_row.locator("span.font-bold").last
    expect(total).to_be_visible(timeout=30000)
    subtotal = prior.exact_label(page, "Subtotal").locator("..").locator("span").last
    expected = sum(prices.values())
    count, quantity, amount = 0, 0, {}
    order = []
    for name in prices:
        locator = page.locator("p").get_by_text(name, exact=True).last
        if locator.is_visible():
            line = locator.locator("../..")
            count += 1
            quantity += int(line.locator(".rounded-full").inner_text())
            amount[name] = money(line.locator(":scope > div").last.inner_text())
            order.append([name, int(locator.bounding_box()["y"])])
    tags = total_row.locator("span.uppercase")
    obs = dict(item_count=count, item_quantity=quantity, line_amount_error=sum(
                   abs(amount[name] - price) if name in amount else price for name, price in prices.items()),
               total_cents=money(total.inner_text()), subtotal_cents=money(subtotal.inner_text()),
               currency=tags.inner_text().strip())
    refs = dict(expected_items=len(prices), expected_quantity=len(prices), expected_total=expected,
                sum_of_rendered_lines=sum(amount.values()), expected_currency="USD")
    info = dict(raw_total=total.inner_text(),
                row_order=[x[0] for x in sorted(order, key=lambda pair: pair[1])])
    return dict(obs=obs, refs=refs, changes=info)


CONTRACT = {
    "catalog": [("filter_visible", "eq", True), ("visible_count", "gt", 0),
                ("minimum_price", "ge", "@floor_cents"), ("reported_count", "ge", "@visible_count"),
                ("missing_prices", "eq", 0), ("duplicate_links", "eq", 0)],
    "search": [("heading_mentions_query", "eq", True), ("visible_count", "gt", 0),
               ("irrelevant_titles", "eq", 0), ("first_link_ok", "eq", True),
               ("first_listed_price", "eq", "@detail_price"), ("missing_prices", "eq", 0),
               ("duplicate_links", "eq", 0)],
    "checkout": [("item_count", "eq", "@expected_items"), ("item_quantity", "eq", "@expected_quantity"),
                 ("line_amount_error", "eq", 0), ("subtotal_cents", "eq", "@expected_total"),
                 ("total_cents", "eq", "@expected_total"), ("currency", "eq", "@expected_currency")],
}


def check_clause(rule, observed):
    key, op, x = rule
    actual = observed["obs"][key]
    expected = observed["refs"][x[1:]] if isinstance(x, str) and x.startswith("@") else x
    if type(expected) is not type(actual):
        return False
    if op == "eq":
        return actual == expected
    if op == "ne":
        return actual != expected
    if type(actual) is not int:
        return False
    return {"lt": actual < expected, "le": actual <= expected,
            "gt": actual > expected, "ge": actual >= expected}[op]


def collect(page, job):
    family = job["family"]
    if family == "checkout":
        url, prices = checkout_input(page, job)
        def observe(fault):
            return checkout(page, url, prices, fault)
    else:
        def observe(fault):
            return listing(page, job, fault)
    control = observe("")
    clauses = CONTRACT[family]
    assert all(check_clause(c, control) for c in clauses), control
    benign = {}
    for mutation in BENIGN[family]:
        case = observe(mutation)
        if all(check_clause(c, case) for c in clauses) and case != control:
            benign[mutation] = case
    faults = prior.FAULTS[family][0] if job["split"] == "development" else HOLDOUT[family]
    mutants = {}
    for mutation in faults:
        case = observe(mutation)
        assert any(not check_clause(c, case) for c in clauses), (mutation, case)
        mutants[mutation] = case
    restore = observe("")
    assert control == restore, "Control failed to restore"
    return dict(job=job, control=control, benign=benign, faults=mutants, chromium=page.context.browser.version)


def worker(jobs):
    with prior.sync_playwright() as engine:
        browser = prior.launch(engine)
        for job in jobs:
            path = HERE / "observations" / f"{job['id']}.json"
            if path.exists():
                continue
            for attempt in range(3):
                page = prior.local_page(browser)
                try:
                    row = collect(page, job)
                    prior.save(path, row)
                    print(job["id"], len(row["benign"]), len(row["faults"]), flush=True)
                    break
                except Exception as error:
                    print(job["id"], type(error).__name__, str(error).splitlines()[0][:400], flush=True)
                    if attempt == 2:
                        prior.save(HERE / "failed" / f"{job['id']}.json", dict(job=job, error=str(error)[:400]))
                finally:
                    page.context.close()
        browser.close()


def manifest():
    return {file.relative_to(HERE.parent).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(HERE.parent.rglob("*"))
            if file.is_file() and HERE not in file.parents and "__pycache__" not in file.parts}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE / "plan.json").is_file()
        prior.save(HERE / "prior_sha256.json", manifest())
        prior.save(HERE / "plan.json", prior.plan())
    elif mode == "verify":
        expected, actual = prior.read(HERE / "prior_sha256.json"), manifest()
        assert all(actual.get(key) == digest for key, digest in expected.items())
        print("Historical files verified:", len(expected))
    elif mode == "capture":
        jobs = prior.read(HERE / "plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, (jobs[i::4] for i in range(4))))
