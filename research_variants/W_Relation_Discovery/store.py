"""Instrument a separate localhost storefront with catalogue and checkout variants."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"S_Application_Mutations"))
import prepare_store as source

source.RUNTIME = source.ROOT / "tmp" / "spree_mutation_w"
source.PORT = 3014
DETAIL = Path("src/app/[country]/[locale]/(storefront)/products/[slug]/page.tsx")

source.LISTING_PATCH = source.LISTING_PATCH.replace(
    '  if (fault === "catalog-empty" && state.filters.priceMin !== undefined) {',
    '''  const money = (cents: number) => "$" + (cents / 100).toFixed(2);
  if (fault === "w-valid-reprice") {
    products = sourceProducts.map(p => p.price ? {...p, price: {...p.price,
      amount_in_cents: p.price.amount_in_cents + 500,
      display_amount: money(p.price.amount_in_cents + 500)}} : p);
  } else if (fault === "w-valid-format") {
    products = sourceProducts.map(p => p.price ? {...p, name: " " + p.name + " ",
      price: {...p.price, display_amount: p.price.display_amount.replace("$", "USD ")}} : p);
  } else if (fault === "w-valid-ties") {
    const p = [...sourceProducts].sort((a,b) => (a.price?.amount_in_cents ?? 0) - (b.price?.amount_in_cents ?? 0))[0]?.price;
    if (p) products = [...sourceProducts].reverse().map(x => ({...x, price: p}));
  } else if (fault === "w-sort-rotate" && sourceProducts.length > 1) {
    products = [...sourceProducts.slice(1), sourceProducts[0]];
  } else if (fault === "w-sort-exchange" && sourceProducts.length > 1) {
    const [a,b] = sourceProducts;
    products = [{...b, price:a.price}, {...a, price:b.price}, ...sourceProducts.slice(2)];
  } else if (fault === "w-sort-duplicate" && sourceProducts.length > 1) {
    products = [sourceProducts[0], {...sourceProducts[0], id:sourceProducts[1].id}, ...sourceProducts.slice(2)];
  } else if (fault === "w-sort-drop" && sourceProducts.length > 1) {
    products = sourceProducts.slice(0, -1);
  } else if (fault === "w-sort-price-shift" && sourceProducts[0]?.price) {
    products = sourceProducts.map(p => p.price ? {...p, price: {...p.price,
      display_amount: money(p.price.amount_in_cents + 347)}} : p);
  } else if (fault === "catalog-empty" && state.filters.priceMin !== undefined) {''')

source.CHECKOUT_PATCH = source.CHECKOUT_PATCH.replace(
    '    if (fault === "summary-missing-row") {',
    '''    if (fault === "w-checkout-discount" || fault === "w-checkout-overcharge") {
      const discount = 7.25;
      const adjustment = fault === "w-checkout-discount" ? -discount : discount;
      presentedCart = {...cartData, discount_total: "-" + discount.toFixed(2),
        display_discount_total: "-$" + discount.toFixed(2), total: (Number(cartData.total) + adjustment).toFixed(2),
        display_total: money(cartData.total, adjustment)};
    } else if (fault === "w-valid-checkout-reorder") {
      presentedCart = {...cartData, items: [second, first, ...rest]};
    } else if (fault === "w-valid-checkout-format") {
      const format = (val: string) => val.replace("$", "USD ");
      presentedCart = {...cartData, display_total: format(cartData.display_total),
        display_item_total: format(cartData.display_item_total),
        items: cartData.items.map(i => ({...i, display_total: format(i.display_total)}))};
    } else if (fault === "w-checkout-shuffle-amount") {
      presentedCart = {...cartData, items: [{...first, display_total: second.display_total},
        {...second, display_total: first.display_total}, ...rest]};
    } else if (fault === "w-checkout-quantity-transfer") {
      const delta = first.quantity > 1 ? -1 : 1;
      presentedCart = {...cartData, items: [{...first, quantity: first.quantity + delta},
        {...second, quantity: second.quantity - delta}, ...rest]};
    } else if (fault === "w-checkout-detached-subtotal") {
      presentedCart = {...cartData, display_item_total: money(cartData.item_total, -5.34)};
    } else if (fault === "summary-missing-row") {''')

DETAIL_PATCH = """
  const work = await headers();
  const fault = work.get("x-local-study-fault");
  let presented = product;
  const reprice = (p: typeof product.price, cents: number, fmt: boolean) => p && ({
    ...p, amount_in_cents: p.amount_in_cents + cents,
    display_amount: cents ? "$" + ((p.amount_in_cents + cents) / 100).toFixed(2)
      : fmt ? p.display_amount.replace("$", "USD ") : p.display_amount
  });
  if (fault === "w-detail-price" || fault === "w-valid-reprice" || fault === "w-valid-format") {
    const cents = fault === "w-detail-price" ? 849 : fault === "w-valid-reprice" ? 500 : 0;
    const fmt = fault === "w-valid-format";
    presented = {...product, name: fmt ? "  " + product.name + "  " : product.name,
      price: reprice(product.price, cents, fmt),
      default_variant: product.default_variant ? {...product.default_variant,
        price:reprice(product.default_variant.price,cents,fmt)} : product.default_variant,
      variants: product.variants?.map(v => ({...v,price:reprice(v.price,cents,fmt)}))};
  } else if (fault === "w-detail-title") {
    presented = {...product, name: "Different product · " + product.name};
  } else if (fault === "w-detail-joint") {
    const change = (p: typeof product.price) => reprice(p, 913, false);
    presented = {...product, name: "Mismatched · " + product.name, price: change(product.price),
      default_variant: product.default_variant ? {...product.default_variant,
        price:change(product.default_variant.price)} : product.default_variant,
      variants: product.variants?.map(v => ({...v,price:change(v.price)}))};
  }
"""


def build():
    source.build()
    detail = source.RUNTIME/DETAIL
    data = detail.read_text(encoding="utf8")
    data = 'import { headers } from "next/headers";\n' + source.replace_once(
        data, "  const storeUrl = getStoreUrl();", DETAIL_PATCH + "\n  const storeUrl = getStoreUrl();")
    data = source.replace_once(data, "{breadcrumbCategory && (\n          <Breadcrumbs",
                               '{breadcrumbCategory && fault !== "w-detail-missing-breadcrumb" && (\n          <Breadcrumbs')
    data = source.replace_once(data, "category={breadcrumbCategory}",
        'category={fault === "w-detail-wrong-category" ? {...breadcrumbCategory, permalink: "wrong-demo-category"} : breadcrumbCategory}')
    data = source.replace_once(data, "<ProductDetails product={product}", "<ProductDetails product={presented}")
    detail.write_text(data, encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        build()
    elif sys.argv[1] == "serve":
        source.serve()
