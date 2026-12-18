"""Record real storefront workflows for a bounded assertion-generation pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
ROOT = VARIANTS.parent
sys.path[:0] = [str(ROOT), str(VARIANTS / "M_P0")]
import common_m
from g_fixtures import launch, local_page, navigate, read, save, sync_playwright
from playwright.sync_api import expect

FAMILIES = ("increase", "remove", "hit", "miss")
PRODUCTS = (
    ("drip-coffee-maker", "Drip Coffee Maker 1.5L", "Coffee"),
    ("high-speed-blender", "High Speed Blender 2.0L", "Blender"),
    ("steam-iron", "Steam Iron 2400W", "Iron"),
    ("automatic-espresso-machine", "Automatic Espresso Machine", "Espresso"),
    ("bagless-upright-vacuum", "Bagless Upright Vacuum", "Vacuum"),
    ("professional-garment-steamer", "Professional Garment Steamer", "Steamer"),
)


def manifest():
    return {
        file.relative_to(VARIANTS).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(VARIANTS.rglob("*"))
        if file.is_file() and HERE not in file.parents and "__pycache__" not in file.parts
    }


def jobs():
    return [
        dict(id=f"{family}_{i}", family=family, target=PRODUCTS[i], other=PRODUCTS[(i+2) % 6],
             split="development" if i < 2 else "heldout", index=i)
        for family in FAMILIES for i in range(len(PRODUCTS))
    ]


def add_product(page, product):
    navigate(page, "/products/" + product[0])
    price = page.locator("main span.text-3xl.font-bold").first.inner_text().strip()
    price = Decimal(price.removeprefix("$").replace(",", ""))
    page.get_by_role("button", name="Add to Cart", exact=True).first.click(timeout=16000)
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name=f"Remove {product[1]}", exact=True).wait_for(timeout=16000)
    return int(price * 100)


def find_row(page, product):
    return page.locator("main div.p-6.flex").filter(
        has=page.get_by_role("button", name=f"Remove {product[1]}", exact=True)
    )


def quantity(row):
    return int(row.locator('button[aria-label="Decrease quantity"] + span').inner_text()) if row.count() else 0


def amount(page, label):
    locator = page.locator("dt").get_by_text(label, exact=True).locator("..").locator("dd")
    return int(Decimal(locator.inner_text().strip().removeprefix("$").replace(",", "")) * 100)


def cart_observation(page, job):
    target, other = (find_row(page, job[key]) for key in ("target", "other"))
    return dict(target_qty=quantity(target), other_qty=quantity(other),
                target_present=bool(target.count()), other_present=bool(other.count()),
                subtotal=amount(page, "Subtotal"), total=amount(page, "Total"))


def cart(page, job):
    target_price = add_product(page, job["target"])
    other_price = add_product(page, job["other"])
    navigate(page, "/cart")
    for key in ("target", "other"):
        expect(find_row(page, job[key])).to_be_visible(timeout=12000)
    before = cart_observation(page, job)
    target = find_row(page, job["target"])
    if job["family"] == "increase":
        target.get_by_role("button", name="Increase quantity").click()
        expect(target.locator('button[aria-label="Decrease quantity"] + span')).to_have_text("2")
        expected_amount, target_qty = target_price * 2 + other_price, 2
    else:
        target.get_by_role("button", name=f"Remove {job['target'][1]}", exact=True).click()
        expect(target).to_have_count(0)
        expected_amount, target_qty = other_price, 0
    summary = page.locator("dt").get_by_text("Total", exact=True).locator("..").locator("dd")
    expect(summary).to_have_text(f"${Decimal(expected_amount) / 100:,.2f}", timeout=12000)
    after = cart_observation(page, job)
    oracle = dict(target_qty=target_qty, other_qty=1, target_present=bool(target_qty),
                  other_present=True, subtotal=expected_amount, total=expected_amount)
    return dict(before=before, after=after, oracle=oracle,
                inputs=dict(target=job["target"][1], other=job["other"][1],
                            target_unit_cents=target_price, other_unit_cents=other_price,
                            target_start_qty=1, other_start_qty=1))


def search(page, job):
    from urllib.parse import parse_qs, urlsplit
    navigate(page, "/products")
    keyword = job["target"][2] if job["family"] == "hit" else f"codex-missing-item-779{job['index']}"
    page.get_by_role("button", name="Open search").click()
    field = page.get_by_placeholder("Search...")
    field.fill(keyword)
    field.press("Enter")
    page.wait_for_url(lambda url: parse_qs(urlsplit(url).query).get("q") == [keyword], timeout=18000)
    cards = page.locator('main a[href*="/products/"]:has(h3)')
    missing = job["family"] == "miss"
    target = cards.filter(has_text=job["target"][1])
    empty = page.get_by_text("No products found", exact=True)
    if missing:
        expect(empty).to_be_visible(timeout=13000)
    else:
        expect(target.first).to_be_visible(timeout=13000)
    results = cards.evaluate_all(r"""rows => rows.map(row => ({
      title: row.querySelector('h3').innerText,
      link: new URL(row.href).pathname,
      price: [...row.querySelectorAll('span')].some(span => /\$\s*[0-9]/.test(span.innerText))
    }))""")
    target_results = [row for row in results if row["title"] == job["target"][1]]
    after = dict(result_count=len(results), target_found=bool(target_results),
                 target_link=target_results[0]["link"] if target_results else "",
                 target_price=target_results[0]["price"] if target_results else False,
                 empty_message=empty.is_visible(), unrelated_count=sum(
                     keyword.casefold() not in row["title"].casefold() for row in results))
    oracle = dict(target_found=not missing, empty_message=missing, unrelated_count=0)
    if missing:
        oracle["result_count"] = 0
    else:
        oracle.update(target_link="/us/en/products/" + job["target"][0], target_price=True)
    return dict(before={}, after=after, oracle=oracle,
                inputs=dict(keyword=keyword, target=job["target"][1],
                            target_path="/us/en/products/" + job["target"][0],
                            known_product_in_catalog=True))


def worker(group):
    with sync_playwright() as engine:
        browser = launch(engine)
        for job in group:
            destination = HERE / "observations" / (job["id"] + ".json")
            if destination.is_file():
                assert read(destination)["job"] == json.loads(json.dumps(job))
                continue
            for attempt in range(3):
                page = local_page(browser)
                try:
                    record = (cart if job["family"] in ("increase", "remove") else search)(page, job)
                    record.update(job=job, chromium=browser.version, url=page.url)
                    record["mismatches"] = {
                        key: [value, record["after"][key]] for key, value in record["oracle"].items()
                        if value != record["after"][key]
                    }
                    save(destination, record)
                    print(job["id"], record["mismatches"], flush=True)
                    break
                except Exception as error:
                    if attempt == 2:
                        raise
                    print(job["id"], type(error).__name__, str(error).splitlines()[0], flush=True)
                finally:
                    page.context.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "capture", "verify"))
    mode = parser.parse_args().mode
    if mode == "freeze":
        assert not (HERE / "prior_sha256.json").exists()
        save(HERE / "prior_sha256.json", manifest())
        save(HERE / "plan.json", jobs())
    elif mode == "verify":
        previous, current = read(HERE / "prior_sha256.json"), manifest()
        changed = [key for key, value in previous.items() if current.get(key) != value]
        assert not changed, changed
        print(f"Verified {len(previous)} prior variant files.")
    else:
        observations = read(HERE / "plan.json")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, (observations[i::3] for i in range(3))))
