"""Bind cart assertions to a product row using storefront semantics."""
from concurrent.futures import ThreadPoolExecutor
import json

from shared import HERE, M, digest, read, save
from g_fixtures import launch, local_page, sync_playwright
from guard_m import measure
from stress import open_live

OUTPUT = HERE / "field_bound_cart"

def build_checks(page, family, slug, title, price, quantity):
    if family == "drawer3":
        link = json.dumps(f"/us/en/products/{slug}")
        row = f'[role="dialog"] li:has(a[href={link}])'
        # Current display prices may be discounted. The crossed-out price
        # uses a different class and is excluded.
        price_selector = row + ' div.text-sm.font-medium span:is(.text-red-600,.text-gray-900)'
    elif family == "page3":
        label = json.dumps(f"Remove {title}", ensure_ascii=False)
        row = f'main div.p-6.flex:has(button[aria-label={label}])'
        price_selector = row + " p.font-semibold"
    else:
        raise ValueError(f"unexpected page type {family}")
    quantity_selector = row + ' button[aria-label="Decrease quantity"] + span'
    if page.locator(row).count() != 1:
        return None
    if any(page.locator(selector).count() != 1 for selector in (price_selector, quantity_selector)):
        return None
    return [dict(selector=price_selector, read="money", expected=price, **{"assert": "exact"}),
            dict(selector=quantity_selector, read="text", expected=quantity, **{"assert": "exact"})]

def worker(files):
    with sync_playwright() as engine:
        browser = launch(engine)
        for path in files:
            out = OUTPUT / (path.stem + ".json")
            if out.exists():
                continue
            job = read(path)
            result_id = "field-binding-" + job["id"]
            for attempt in range(2):
                page = local_page(browser)
                try:
                    open_live(page, job)
                    product = job["product"]
                    # Expected scalar values are supplied by the test contract.
                    patch = build_checks(page, job["family"], product["slug"], product["name"],
                                         job["gold"][0]["expected"], job["gold"][1]["expected"])
                    result = measure(page, job, dict(patch=patch, request_id=result_id), browser.version)
                    save(out, dict(patch=patch, fixture_hash=digest(job), result=result))
                    print(job["id"], result["independent"], flush=True)
                    break
                except Exception as exc:
                    print(path.stem, type(exc).__name__, str(exc).splitlines()[0][:120], flush=True)
                    if attempt:
                        raise
                finally:
                    page.context.close()
        browser.close()

if __name__ == "__main__":
    paths = sorted((M / "stress" / "fixtures").glob("*.json"))
    assert len(paths) == 36
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, [paths[i::4] for i in range(4)]))
    assert len(list(OUTPUT.glob("*.json"))) == 36
