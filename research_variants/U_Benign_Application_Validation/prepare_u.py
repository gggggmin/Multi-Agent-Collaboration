"""Extend a separate localhost storefront copy with benign and faulty changes."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "S_Application_Mutations"))
import prepare_store as source

source.RUNTIME = source.ROOT / "tmp" / "spree_mutation_u"
source.PORT = 3012
source.LISTING_PATCH = source.LISTING_PATCH.replace(
    '  } else if (fault === "catalog-bad-count") {',
    '''  } else if (fault === "benign-catalog-subset" && state.filters.priceMin !== undefined) {
    products = sourceProducts.slice(0, Math.max(1, sourceProducts.length - 3));
  } else if (fault === "benign-catalog-reprice" && sourceProducts[0]?.price && state.filters.priceMin !== undefined) {
    const original = sourceProducts[0].price;
    const cents = original.amount_in_cents + 357;
    const price = {...original, amount_in_cents: cents, display_amount: `$${(cents / 100).toFixed(2)}`};
    products = [{...sourceProducts[0], price}, ...sourceProducts.slice(1)];
  } else if (fault === "benign-search-subset" && state.query) {
    products = sourceProducts.slice(0, Math.max(1, sourceProducts.length - 1));
  } else if (fault === "benign-search-spaces" && state.query && sourceProducts.length) {
    products = [{...sourceProducts[0], name: sourceProducts[0].name.replaceAll(" ", "  ")}, ...sourceProducts.slice(1)];
  } else if (fault === "catalog-joint-empty" && state.filters.priceMin !== undefined) {
    products = [];
  } else if (fault === "search-joint-card" && state.query && sourceProducts[0]?.price) {
    const first = sourceProducts[0];
    products = [{...first, slug: "unlisted-study-product",
      price: {...first.price, display_amount: ""}}, ...sourceProducts.slice(1)];
  } else if (fault === "catalog-bad-count") {''').replace(
    'const totalCount = fault === "catalog-bad-count" ? 0 : productsResponse.meta.count;',
    '''const totalCount = fault === "catalog-bad-count" ? 0
    : fault === "benign-catalog-subset" || fault === "benign-search-subset" ? products.length
    : productsResponse.meta.count;''')

source.CHECKOUT_PATCH = source.CHECKOUT_PATCH.replace(
    '    if (fault === "summary-missing-row") {',
    '''    if (fault === "benign-summary-reorder") {
      presentedCart = { ...cartData, items: [second, first, ...rest] };
    } else if (fault === "benign-summary-format") {
      const format = (value: string) => value.replace("$", "USD ");
      presentedCart = { ...cartData, display_total: format(cartData.display_total),
        display_item_total: format(cartData.display_item_total),
        items: cartData.items.map(item => ({...item, display_total: format(item.display_total)})) };
    } else if (fault === "summary-joint-totals") {
      presentedCart = { ...cartData, display_total: money(cartData.total, 11.23),
        display_item_total: money(cartData.item_total, 11.23) };
    } else if (fault === "summary-missing-row") {''')

if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        source.build()
    elif sys.argv[1] == "serve":
        source.serve()
