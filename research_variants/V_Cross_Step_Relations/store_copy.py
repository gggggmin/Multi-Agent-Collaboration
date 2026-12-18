"""Prepare a separate local storefront with cart presentation mutations."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "S_Application_Mutations"))
import prepare_store as store

store.RUNTIME = store.ROOT / "tmp" / "spree_mutation_v"
store.PORT = 3013
CART = Path("src/app/[country]/[locale]/(storefront)/cart/page.tsx")
PROJECTION = r"""
  const { cart: contextCart, loading: contextLoading, updateItem, removeItem } = useCart();
  const originalCart = studyCart ?? contextCart;
  const loading = studyCart ? false : contextLoading;
  const localStudy = studyMutation;
  let cart = originalCart;
  if (cart && localStudy?.kind && cart.items && cart.items.length > 1) {
    const target = cart.items.find(x => x.name === localStudy.target);
    const others = cart.items.filter(x => x.name !== localStudy.target);
    const companion = others[0];
    const money = (n: number) => `$${n.toFixed(2)}`;
    const cents = (text: string) => Number(text.replace(/[^0-9.-]/g, ""));
    const adjustment = (item: LineItem, delta: number) => ({...item, quantity: item.quantity + delta});
    const kind = localStudy.kind;
    if (kind === "benign-permutation") {
      cart = {...cart, items: [...cart.items].reverse()};
    } else if (kind === "benign-currency-format") {
      const format = (text: string) => text.replace("$", "USD ");
      cart = {...cart, display_item_total: format(cart.display_item_total),
        display_total: format(cart.display_total),
        items: cart.items.map(item => ({...item, display_price: format(item.display_price)}))};
    } else if (kind === "dev-total-drift") {
      cart = {...cart, display_total: money(Number(cart.total) + 3.67)};
    } else if (kind === "dev-companion-count" && companion) {
      cart = {...cart, items: cart.items.map(item => item.id === companion.id ? adjustment(item, 1) : item)};
    } else if (kind === "hold-joint-summary") {
      cart = {...cart, display_item_total: money(Number(cart.item_total) + 11.05),
        display_total: money(Number(cart.total) + 11.05)};
    } else if (kind === "hold-price-swap" && others.length >= 2) {
      const [a, b] = others;
      cart = {...cart, items: cart.items.map(item => item.id === a.id ? {...item, display_price: b.display_price}
        : item.id === b.id ? {...item, display_price: a.display_price} : item)};
    } else if (kind === "hold-count-offset" && others.length >= 2) {
      const [a, b] = others;
      cart = {...cart, items: cart.items.map(item => item.id === a.id ? adjustment(item, 1)
        : item.id === b.id ? adjustment(item, item.quantity > 1 ? -1 : 1) : item)};
    } else if (kind === "hold-reload-stale") {
      if (target && localStudy.before > 0) {
        const delta = localStudy.before - target.quantity;
        cart = {...cart, display_item_total: money(Number(cart.item_total) + cents(target.display_price) * delta),
          display_total: money(Number(cart.total) + cents(target.display_price) * delta),
          items: cart.items.map(item => item.id === target.id ? {...item, quantity: localStudy.before} : item)};
      } else if (!target && companion) {
        cart = {...cart, items: [{...companion, id: "local-study-restored", name: localStudy.target,
          quantity: localStudy.before}, ...cart.items]};
      }
    }
  }
"""


def build():
    store.build()
    file = store.RUNTIME / CART
    text = file.read_text(encoding="utf8")
    text = store.replace_once(text, "import type { LineItem }", "import type { Cart, LineItem }")
    text = store.replace_once(text, "export default function CartPage() {",
        """export default function CartPage({studyCart, studyMutation}: {
          studyCart: Cart | null;
          studyMutation: {kind: string; target: string; before: number};
        }) {""")
    text = store.replace_once(text, "  const { cart, loading, updateItem, removeItem } = useCart();", PROJECTION)
    text = store.replace_once(text,
        '<div className="container mx-auto px-4 sm:px-6 lg:px-8  py-8">\n      <h1 className="text-3xl',
        '<div data-v-study={localStudy === null ? "pending" : localStudy.kind || "control"} className="container mx-auto px-4 sm:px-6 lg:px-8  py-8">\n      <h1 className="text-3xl')
    file.with_name("StudyCartContent.tsx").write_text(text, encoding="utf8")
    file.write_text("""import { Suspense } from "react";
import { getCart } from "@/lib/data/cart";
import Cart from "./StudyCartContent";
type Props = {searchParams: Promise<Record<string, string | undefined>>};
async function StudyCart({searchParams}: Props) {
  const [parameters, cart] = await Promise.all([searchParams, getCart()]);
  return <Cart studyCart={cart} studyMutation={{kind: parameters.v_fault ?? "",
    target: parameters.v_target ?? "", before: Number(parameters.v_before ?? "0")}} />;
}
export default function Page(props: Props) {
  return <Suspense><StudyCart {...props}/></Suspense>;
}
""", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        build()
    elif sys.argv[1] == "serve":
        store.serve()
