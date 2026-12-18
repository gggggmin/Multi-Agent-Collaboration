"""Fresh real-browser cart trials with equal quantities in different rows."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import random
from playwright.sync_api import expect

from paths_o import HERE, M, read, save
from cart_binding import build_checks
from g_fixtures import launch, local_page, navigate, sync_playwright
from g_guard import execute
from guard_m import MUTATE
from run_spree_live import frozen_page

def scenarios():
    previous = read(M / "stress" / "plan_checked.json")
    pool = [j["product"] for j in previous[:30]]
    assert len({p["slug"] for p in pool}) == 30
    old = {frozenset(x["items"]) for x in previous}
    rng = random.Random(95314)
    samples = []
    promos = {"professional-garment-steamer": "100.00", "bagless-upright-vacuum": "150.00"}
    for i in range(12):
        family = ("page3", "drawer3")[i % 2]
        target = pool[i]
        while True:
            comp = rng.sample([p for p in pool if p["slug"] != target["slug"]], 2)
            products = [target, *comp]
            rng.shuffle(products)
            group = frozenset(p["slug"] for p in products)
            if group not in old:
                old.add(group)
                break
        samples.append(dict(id=f"fresh_{i:02}", family=family, products=products,
                            target=target, twin=comp[0], quantity=str(2 + (i//2)%2),
                            expected_price=promos.get(target["slug"], target["price"].lstrip("$"))))
    return samples

def row_for(page, family, product):
    name = f"Remove {product['name']}"
    scope = page.locator("main") if family == "page3" else page.get_by_role("dialog")
    button = page.get_by_role("button", name=name, exact=True)
    return scope.locator("div.p-6.flex" if family == "page3" else "li").filter(has=button)

def open_case(page, job):
    for p in job["products"]:
        navigate(page, "/products/" + p["slug"])
        page.get_by_role("button", name="Add to Cart", exact=True).first.click(timeout=16000)
        page.get_by_role("dialog").get_by_role("link", name="Checkout", exact=True).wait_for(timeout=16000)
    if job["family"] == "page3":
        navigate(page, "/cart")
    for p in (job["target"], job["twin"]):
        row = row_for(page, job["family"], p)
        plus = row.get_by_role("button", name="Increase quantity")
        for quantity in range(2, int(job["quantity"])+1):
            plus.click(timeout=12000)
            expect(row.locator('button[aria-label="Decrease quantity"] + span')).to_have_text(
                str(quantity), timeout=10000)
    return row_for(page, job["family"], job["target"]), row_for(page, job["family"], job["twin"])

def record(page, job, browser_version):
    row, twin = open_case(page, job)
    target = job["target"]
    patch = build_checks(page, job["family"], target["slug"], target["name"],
                         job["expected_price"], job["quantity"])
    assert patch is not None
    # Mark fields through the preselected cart row and its business role.
    price = (row.locator("p.font-semibold") if job["family"] == "page3"
             else row.locator("div.text-sm.font-medium span").filter(has_text=job["expected_price"]))
    qty = row.locator('button[aria-label="Decrease quantity"] + span')
    for locator, label in [(price, "data-m0"), (qty, "data-m1"), (row, "data-row-m"),
                           (twin.locator('button[aria-label="Decrease quantity"] + span'), "data-twin")]:
        locator.evaluate("(node, name) => node.setAttribute(name, '')", label)
    assert execute(page, patch) is True
    snap = frozen_page(page.context, page)
    body = snap.locator("body").evaluate("node=>node.innerHTML")
    wrong = [patch[0], dict(patch[1], selector="[data-twin]")]
    cases = [
        ("clean", None, None, True),
        ("bad", 0, "$" + str(Decimal(job["expected_price"]) + Decimal("0.01")), False),
        ("bad", 1, str(int(job["quantity"]) + 1), False),
        ("move", None, None, True),
        ("end", None, None, True),
        ("format", None, None, True),
    ]
    probes = []
    for mode, field, value, expected in cases:
        if mode != "clean":
            assert snap.evaluate(MUTATE, dict(body=body, family=job["family"], mode=mode, k=field,
                                             value=value, hold=True))
        probes.append(dict(mode=mode, field=field, expected=expected, strong=execute(snap, patch),
                           crossed_row=execute(snap, wrong)))
    snap.close()
    assert probes[0]["crossed_row"] is True and probes[2]["crossed_row"] is True
    assert all(p["strong"] is p["expected"] for p in probes)
    return dict(job=job, patch=patch, probes=probes, browser=browser_version)

def worker(jobs):
    with sync_playwright() as engine:
        browser = launch(engine)
        for job in jobs:
            dest = HERE / "fresh_cart" / (job["id"] + ".json")
            if dest.exists():
                assert read(dest)["job"] == job
                continue
            for attempt in range(2):
                page = local_page(browser)
                try:
                    save(dest, record(page, job, browser.version))
                    print(job["id"], job["family"], job["quantity"], flush=True)
                    break
                except Exception as exc:
                    print(job["id"], type(exc).__name__, str(exc).splitlines()[0], flush=True)
                    if attempt:
                        raise
                finally:
                    page.context.close()
        browser.close()

if __name__ == "__main__":
    jobs = scenarios()
    save(HERE / "fresh_cart_plan.json", jobs)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(worker, (jobs[i::3] for i in range(3))))
