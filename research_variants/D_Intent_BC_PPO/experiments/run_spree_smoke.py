"""Check product browsing and shopping cart on the local Spree storefront."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from time import perf_counter, sleep

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STOREFRONT = ROOT / "my-store/apps/storefront"
URL = "http://127.0.0.1:3001/us/en"


def product_catalog(page):
    response = page.goto(URL + "/products", wait_until="domcontentloaded", timeout=120_000)
    assert response and response.ok, f"Catalog HTTP status: {response.status if response else None}"
    links = page.locator('a[href*="/products/"]')
    expect(links.first).to_be_visible(timeout=20_000)
    return links.first


def product_detail(page):
    link = product_catalog(page)
    href = link.get_attribute("href")
    assert href
    response = page.goto(f"http://127.0.0.1:3001{href}", wait_until="domcontentloaded")
    assert response and response.ok
    expect(page.get_by_role("heading", level=1)).to_be_visible()
    return href


def add_to_cart(page):
    href = product_detail(page)
    button = page.get_by_role("button", name=re.compile("add to cart", re.I))
    expect(button.first).to_be_enabled()
    button.first.click()
    checkout = page.get_by_role("dialog").get_by_role("link", name=re.compile("^checkout$", re.I))
    expect(checkout).to_be_visible(timeout=20_000)
    return href


def empty_cart(page):
    response = page.goto(URL + "/cart", wait_until="domcontentloaded")
    assert response and response.ok
    expect(page.get_by_text("Your cart is empty", exact=True).first).to_be_visible()
    return "/us/en/cart"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = {"catalog": product_catalog, "product_detail": product_detail,
             "add_to_cart": add_to_cart, "empty_cart": empty_cart}
    rows = []
    with (out / "next.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            ["node", "node_modules/next/dist/bin/next", "dev",
             "--hostname", "127.0.0.1", "--port", "3001"],
            cwd=STOREFRONT, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                api = playwright.request.new_context()
                deadline = perf_counter() + 90
                while perf_counter() < deadline:
                    try:
                        # The development server can compile the first request lazily.
                        response = api.get("http://127.0.0.1:3001/favicon.ico", timeout=2000)
                        if response.status < 500:
                            break
                    except Exception:
                        if server.poll() is not None:
                            raise RuntimeError("Next exited before becoming ready. See next.log.")
                    sleep(0.5)
                else:
                    raise RuntimeError("Next did not become ready. See next.log.")
                api.dispose()
                for name, check in cases.items():
                    page = browser.new_page()
                    started = perf_counter()
                    try:
                        evidence = check(page)
                        rows.append({"case": name, "pass": True, "route": str(evidence) if isinstance(evidence, str) else page.url})
                    except Exception as exc:
                        rows.append({"case": name, "pass": False, "error": str(exc), "url": page.url})
                    finally:
                        rows[-1]["seconds"] = round(perf_counter() - started, 3)
                        page.context.close()
                browser.close()
        finally:
            server.terminate()
            server.wait(timeout=10)
    report = {"system": "Spree Storefront", "mode": "functional_browser_smoke",
              "passed": sum(row["pass"] for row in rows), "total": len(rows), "cases": rows}
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
