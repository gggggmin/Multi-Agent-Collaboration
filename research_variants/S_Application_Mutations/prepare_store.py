"""Build a localhost-only instrumented copy of the storefront."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "my-store" / "apps" / "storefront"
RUNTIME = ROOT / "tmp" / "spree_mutation_s"
LISTING = Path("src/components/products/ProductListing.tsx")
CHECKOUT = Path("src/app/[country]/[locale]/(checkout)/checkout/[id]/page.tsx")
PORT = 3011

LISTING_PATCH = """
  const fault = (await headers()).get("x-local-study-fault");
  const sourceProducts = productsResponse.data;
  let products = sourceProducts;
  if (fault === "catalog-empty" && state.filters.priceMin !== undefined) {
    products = [];
  } else if (fault === "catalog-below-floor" && sourceProducts[0]?.price && state.filters.priceMin !== undefined) {
    const amount = state.filters.priceMin * 100 - 1;
    const price = { ...sourceProducts[0].price, amount_in_cents: amount, display_amount: `$${(amount / 100).toFixed(2)}` };
    products = [{ ...sourceProducts[0], price }, ...sourceProducts.slice(1)];
  } else if (fault === "catalog-duplicate" && sourceProducts.length > 1) {
    products = [sourceProducts[0], { ...sourceProducts[0], id: sourceProducts[1].id }, ...sourceProducts.slice(2)];
  } else if (fault === "catalog-no-price" && sourceProducts.length > 1) {
    products = sourceProducts.map((product, index) =>
      index === 1 && product.price ? { ...product, price: { ...product.price, display_amount: "" } } : product);
  } else if (fault === "catalog-bad-count") {
    // The grid still shows real results, but the text count reports zero.
  } else if (fault === "search-empty" && state.query) {
    products = [];
  } else if (fault === "search-mismatch" && state.query && sourceProducts.length) {
    products = [{ ...sourceProducts[0], name: "Unrelated Demo Item" }, ...sourceProducts.slice(1)];
  } else if (fault === "search-wrong-link" && state.query && sourceProducts.length) {
    products = [{ ...sourceProducts[0], slug: "unlisted-study-product" }, ...sourceProducts.slice(1)];
  } else if (fault === "search-price" && state.query && sourceProducts[0]?.price) {
    const price = sourceProducts[0].price;
    const value = price.amount_in_cents + 567;
    products = [{ ...sourceProducts[0], price: { ...price, amount_in_cents: value, display_amount: `$${(value / 100).toFixed(2)}` } }, ...sourceProducts.slice(1)];
  }
  const totalCount = fault === "catalog-bad-count" ? 0 : productsResponse.meta.count;
"""

CHECKOUT_PATCH = """
  const fault = (await headers()).get("x-local-study-fault");
  const money = (amount: string, adjustment: number) => `$${(Number(amount) + adjustment).toFixed(2)}`;
  let presentedCart = cartData;
  if (cartData?.items && cartData.items.length >= 2) {
    const [first, second, ...rest] = cartData.items;
    if (fault === "summary-missing-row") {
      presentedCart = { ...cartData, items: [second, ...rest] };
    } else if (fault === "summary-wrong-count") {
      presentedCart = { ...cartData, items: [{ ...first, quantity: first.quantity + 1 }, second, ...rest] };
    } else if (fault === "summary-double-total") {
      presentedCart = { ...cartData, display_total: money(cartData.total, 11.23) };
    } else if (fault === "summary-crossed-amounts") {
      presentedCart = { ...cartData, items: [
        { ...first, display_total: second.display_total },
        { ...second, display_total: first.display_total }, ...rest
      ] };
    } else if (fault === "summary-subtotal-only") {
      presentedCart = { ...cartData, display_item_total: money(cartData.item_total, 3.21) };
    } else if (fault === "summary-wrong-currency") {
      presentedCart = { ...cartData, currency: "EUR" };
    }
  }
"""


def replace_once(text, old, replacement):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source around {old!r}")
    return text.replace(old, replacement)


def build():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for folder in ("src", "messages", "public"):
        shutil.copytree(SOURCE / folder, RUNTIME / folder, dirs_exist_ok=True)
    for file in ("package.json", "tsconfig.json", "postcss.config.mjs", "next.config.ts", "next-env.d.ts"):
        shutil.copy2(SOURCE / file, RUNTIME / file)
    dependencies = RUNTIME / "node_modules"
    if not dependencies.exists():
        subprocess.run([
            "powershell.exe", "-NoProfile", "-Command",
            "New-Item -ItemType Junction -Path $env:STUDY_JUNCTION -Target $env:STUDY_DEPENDENCIES | Out-Null",
        ], check=True, env=os.environ | dict(STUDY_JUNCTION=str(dependencies),
                                            STUDY_DEPENDENCIES=str(SOURCE / "node_modules")))
    listing = (SOURCE / LISTING).read_text(encoding="utf8")
    listing = 'import { headers } from "next/headers";\n' + replace_once(
        listing, "  const products = productsResponse.data;\n  const totalCount = productsResponse.meta.count;",
        LISTING_PATCH.rstrip())
    (RUNTIME / LISTING).write_text(listing, encoding="utf8")
    checkout = (SOURCE / CHECKOUT).read_text(encoding="utf8")
    checkout = 'import { headers } from "next/headers";\n' + replace_once(
        checkout, "  const initialData: CheckoutInitialData", CHECKOUT_PATCH + "\n  const initialData: CheckoutInitialData")
    checkout = replace_once(checkout, "cart: cartData,", "cart: presentedCart!,")
    (RUNTIME / CHECKOUT).write_text(checkout, encoding="utf8")
    for module in (LISTING, CHECKOUT):
        print(module.name, hashlib.sha256((RUNTIME / module).read_bytes()).hexdigest())


def serve():
    settings = {}
    for line in (SOURCE / ".env.local").read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "SPREE_PUBLISHABLE_KEY":
            settings[key.strip()] = value.strip().strip("'\"")
    if not settings.get("SPREE_PUBLISHABLE_KEY"):
        raise RuntimeError("The local storefront publishable key is unavailable.")
    settings["SPREE_API_URL"] = "http://127.0.0.1:3000"
    settings["NEXT_TELEMETRY_DISABLED"] = "1"
    subprocess.run(["node", str(SOURCE / "node_modules/next/dist/bin/next"), "dev", "--webpack",
                    "--hostname", "127.0.0.1", "--port", str(PORT)],
                   cwd=RUNTIME, env=os.environ | settings, check=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        build()
    elif sys.argv[1] == "serve":
        serve()
