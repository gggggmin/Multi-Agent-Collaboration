"""Capture raw product rows in paired live cart workflows."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import sys
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(VARIANTS / "Q_Three_Approaches"))
from capture import add_product, find_row, launch, local_page, navigate, read, save, sync_playwright
from playwright.sync_api import expect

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
FAMILIES = ("increase", "remove", "undo")
DEV_FAULTS = ("dev-total-drift", "dev-companion-count")
FAULTS = ("hold-joint-summary", "hold-price-swap", "hold-count-offset", "hold-reload-stale")
BENIGN = ("benign-permutation", "benign-currency-format")
BASE = "http://127.0.0.1:3013/us/en/cart"


def plan():
    return [dict(id=f"{family}_{i}", family=family, i=i,
                 split="development" if i < 2 else "holdout",
                 products=[PRODUCTS[i], PRODUCTS[(i+1)%8], PRODUCTS[(i+3)%8]])
            for family in FAMILIES for i in range(8)]


def money(text):
    return int(Decimal(text.strip().removeprefix("USD").strip().removeprefix("$").replace(",", "")) * 100)


def snapshot(page):
    rows = page.locator("main div.p-6.flex:has(button[aria-label^='Remove '])")
    rows.first.wait_for(timeout=30000)
    values = rows.evaluate_all("""nodes => nodes.map(n => ({
       id: n.querySelector("h3").innerText,
       unit: n.querySelector("p.font-semibold").innerText,
       qty: n.querySelector('button[aria-label="Decrease quantity"] + span').innerText
    }))""")
    result = [dict(id=row["id"], qty=int(row["qty"]), unit=money(row["unit"])) for row in values]
    summary = {}
    raw_money = [row["unit"] for row in values]
    for label in ("Subtotal", "Total"):
        locator = page.locator("main dt").get_by_text(label, exact=True).locator("..").locator("dd")
        raw = locator.inner_text()
        summary[label.lower()] = money(raw)
        raw_money.append(raw)
    return dict(rows=result, **summary), raw_money


def wait_quantity(page, product, value):
    row = find_row(page, product)
    expect(row.locator('button[aria-label="Decrease quantity"] + span')).to_have_text(str(value), timeout=16000)


def change(page, product, mode, expected):
    control = find_row(page, product).get_by_role("button", name=mode + " quantity")
    control.click(timeout=16000)
    wait_quantity(page, product, expected)


def by_id(snapshot):
    return {row["id"]: (row["qty"], row["unit"]) for row in snapshot["rows"]}


def same_state(a, b):
    return (by_id(a), a["subtotal"], a["total"]) == (by_id(b), b["subtotal"], b["total"])


def expected_state(snap, target, delta):
    rows = [dict(row, qty=row["qty"]+(delta if row["id"] == target else 0)) for row in snap["rows"]]
    rows = [row for row in rows if row["qty"] > 0]
    total = sum(row["unit"]*row["qty"] for row in rows)
    return dict(rows=rows, total=total, subtotal=total)


def wait_summary(page, expected):
    total = page.locator("main dt").get_by_text("Total", exact=True).locator("..").locator("dd")
    expect(total).to_have_text(f"${Decimal(expected)/100:,.2f}", timeout=18000)


def variant(page, kind, target, old_qty):
    params = urlencode(dict(v_fault=kind, v_target=target, v_before=old_qty))
    result = page.goto(BASE + "?" + params, wait_until="domcontentloaded", timeout=90000)
    assert result and result.ok
    expect(page.locator("main [data-v-study]")).to_have_attribute("data-v-study", kind or "control", timeout=35000)
    if kind == "benign-currency-format":
        expect(page.locator("main dt").get_by_text("Total", exact=True).locator("..").locator("dd")).to_contain_text("USD")
    return snapshot(page)


def capture(page, job):
    products = job["products"]
    target, name = products[0]
    for product in products:
        add_product(page, product)
    navigate(page, "/cart")
    for product in products:
        wait_quantity(page, product, 1)
    # Both non-target rows have two units so an offset can preserve the overall item count.
    for product in products[1:]:
        change(page, product, "Increase", 2)
    if job["i"] % 2:
        change(page, products[0], "Increase", 2)
    before, _ = snapshot(page)
    assert len(by_id(before)) == 3 and same_state(before, expected_state(before, name, 0))
    old_qty = by_id(before)[name][0]
    first_delta = -old_qty if job["family"] == "remove" else 1
    if job["family"] == "remove":
        find_row(page, products[0]).get_by_role("button", name=f"Remove {name}", exact=True).click(timeout=16000)
        expect(find_row(page, products[0])).to_have_count(0, timeout=18000)
    else:
        change(page, products[0], "Increase", old_qty+1)
    expected_mid = expected_state(before, name, first_delta)
    wait_summary(page, expected_mid["total"])
    mid, _ = snapshot(page)
    assert same_state(mid, expected_mid)
    fault_kinds = DEV_FAULTS if job["split"] == "development" else FAULTS
    persistent = [kind for kind in fault_kinds if kind != "hold-reload-stale"]
    faulty_mid = {}
    if job["family"] == "undo":
        for kind in persistent:
            faulty_mid[kind], _ = variant(page, kind, name, old_qty)
            assert not same_state(faulty_mid[kind], mid)
        navigate(page, "/cart")
        wait_quantity(page, products[0], old_qty+1)
    if job["family"] == "undo":
        change(page, products[0], "Decrease", old_qty)
        wait_summary(page, before["total"])
    after, _ = snapshot(page)
    assert same_state(after, before if job["family"] == "undo" else mid)
    reload, canonical_raw = variant(page, "", name, old_qty)
    assert same_state(after, reload)
    stages = dict(before=before, mid=mid, after=after, reload=reload)
    benign = {}
    for kind in BENIGN:
        observed, raw = variant(page, kind, name, old_qty)
        assert same_state(observed, reload)
        assert observed != reload or raw != canonical_raw, kind
        benign[kind] = stages | {"reload": observed}
    faults = {}
    for kind in fault_kinds:
        projected_qty = old_qty + (job["family"] == "undo")
        observed, _ = variant(page, kind, name, projected_qty)
        if same_state(observed, reload):
            # The isolated page calculates its mode on hydration. Recheck the projection.
            observed, _ = variant(page, kind, name, projected_qty)
        assert not same_state(observed, reload), (kind, observed)
        faults[kind] = stages | {"reload": observed}
        if kind in persistent:
            faults[kind].update(mid=faulty_mid.get(kind, observed), after=observed)
    recovered, _ = variant(page, "", name, old_qty)
    assert same_state(recovered, reload)
    return dict(job=job, target=name, actions=[first_delta] if job["family"] != "undo" else [1,-1],
                clean=stages, benign=benign, faults=faults, chromium=page.context.browser.version)


def worker(jobs):
    with sync_playwright() as engine:
        browser = launch(engine)
        for job in jobs:
            path = HERE/"trajectories"/f"{job['id']}.json"
            if path.exists():
                continue
            for attempt in range(3):
                page = local_page(browser)
                try:
                    save(path, capture(page, job))
                    print(job["id"], "verified", flush=True)
                    break
                except Exception as error:
                    print(job["id"], type(error).__name__, str(error).splitlines()[0][:240], flush=True)
                    if attempt == 2:
                        save(HERE/"failed"/f"{job['id']}.json", dict(job=job, error_type=type(error).__name__))
                finally:
                    page.context.close()
        browser.close()


def manifest():
    return {file.relative_to(VARIANTS).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(VARIANTS.rglob("*")) if file.is_file() and HERE not in file.parents
            and "__pycache__" not in file.parts}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        assert not (HERE/"plan.json").exists()
        save(HERE/"prior_sha256.json", manifest())
        save(HERE/"plan.json", plan())
    elif mode == "verify":
        previous, current = read(HERE/"prior_sha256.json"), manifest()
        assert all(current.get(key) == digest for key,digest in previous.items())
        print("Historical files verified:", len(previous))
    elif mode == "capture":
        jobs = read(HERE/"plan.json")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, (jobs[i::4] for i in range(4))))
