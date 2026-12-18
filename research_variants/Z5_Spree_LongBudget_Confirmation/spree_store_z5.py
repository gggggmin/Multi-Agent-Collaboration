"""Prepare and serve an isolated Spree storefront (port 3017) with 5 independent deep cart faults."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "my-store/apps/storefront"
RUNTIME = ROOT / "tmp/spree_mutation_z5"
CART = Path("src/app/[country]/[locale]/(storefront)/cart/page.tsx")
PORT = 3017


def replace_once(text, old, new):
    assert text.count(old) == 1, f"Expected 1 occurrence of: {old}"
    return text.replace(old, new)


def build():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for folder in ("src", "messages", "public"):
        shutil.copytree(SOURCE / folder, RUNTIME / folder, dirs_exist_ok=True)
    for filename in ("package.json", "tsconfig.json", "postcss.config.mjs", "next.config.ts", "next-env.d.ts"):
        shutil.copy2(SOURCE / filename, RUNTIME / filename)
    deps = RUNTIME / "node_modules"
    if not deps.exists():
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "New-Item -ItemType Junction -Path $env:STUDY_JUNCTION -Target $env:STUDY_DEPENDENCIES | Out-Null"],
            check=True,
            env=os.environ | dict(STUDY_JUNCTION=str(deps), STUDY_DEPENDENCIES=str(SOURCE / "node_modules")),
        )

    original = (SOURCE / CART).read_text(encoding="utf-8")
    s = replace_once(
        original,
        "const { cart, loading, updateItem, removeItem } = useCart();",
        "const { cart, loading, updating, updateItem, removeItem } = useCart();",
    )
    # Fault 1: wrong_item_removed_deep (items >= 3 && item.quantity >= 2)
    s = replace_once(
        s,
        "await removeItem(item.id);",
        "await removeItem(cart?.items?.length >= 3 && item.quantity >= 2 ? cart.items.find(x => x.id !== item.id)!.id : item.id);",
    )
    # Fault 2 & 3 (mutually disjoint):
    #   decrement_noop_deep (items >= 3 && item.quantity >= 2)
    #   decrement_double_drop (items == 2 && item.quantity >= 3)
    s = replace_once(
        s,
        "updateItem(item.id, Math.max(1, item.quantity - 1))",
        "updateItem(item.id, cart.items.length >= 3 && item.quantity >= 2 ? item.quantity : (cart.items.length === 2 && item.quantity >= 3 ? Math.max(1, item.quantity - 2) : Math.max(1, item.quantity - 1)))",
    )
    # Fault 4: increment_double_jump (items >= 3 && total_quantity >= 5 && item.quantity == 1)
    s = replace_once(
        s,
        "onIncrement={() => updateItem(item.id, item.quantity + 1)}",
        "onIncrement={() => updateItem(item.id, item.quantity + (cart.items.length >= 3 && cart.total_quantity >= 5 && item.quantity === 1 ? 2 : 1))}",
    )
    # Fault 5: subtotal_drift_deep (items >= 3 && total_quantity >= 6)
    s = replace_once(
        s,
        "{cart.display_item_total}",
        "{cart.items.length >= 3 && cart.total_quantity >= 6 ? `$${(Number(cart.item_total) + 3.45).toFixed(2)}` : cart.display_item_total}",
    )
    # Readiness markers (identical to Z4)
    s = replace_once(
        s,
        '<div className="container mx-auto px-4 sm:px-6 lg:px-8  py-16">',
        '<div data-z4-ready="1" data-z4-updating={updating ? "1" : "0"} className="container mx-auto px-4 sm:px-6 lg:px-8  py-16">',
    )
    s = replace_once(
        s,
        '<div className="container mx-auto px-4 sm:px-6 lg:px-8  py-8">\n      <h1',
        '<div data-z4-ready="1" data-z4-updating={updating ? "1" : "0"} className="container mx-auto px-4 sm:px-6 lg:px-8  py-8">\n      <h1',
    )
    (RUNTIME / CART).write_text(s, encoding="utf-8")

    provider = Path("src/contexts/CartContext.tsx")
    provider_original = (SOURCE / provider).read_text(encoding="utf-8")
    provider_copy = replace_once(
        provider_original,
        "{children}</CartContext.Provider>",
        '<span hidden data-z4-provider-ready={loading ? "0" : "1"} data-z4-provider-updating={updating ? "1" : "0"}/>{children}</CartContext.Provider>',
    )
    (RUNTIME / provider).write_text(provider_copy, encoding="utf-8")

    (HERE / "spree_source_hashes.json").write_text(
        json.dumps(
            {
                "source": hashlib.sha256(original.encode()).hexdigest(),
                "mutated": hashlib.sha256(s.encode()).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Prepared isolated Z5 storefront at", RUNTIME, flush=True)


def serve():
    settings = {}
    for line in (SOURCE / ".env.local").read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "SPREE_PUBLISHABLE_KEY":
            settings[key.strip()] = value.strip().strip("'\"")
    assert settings.get("SPREE_PUBLISHABLE_KEY")
    settings.update(SPREE_API_URL="http://127.0.0.1:3000", NEXT_TELEMETRY_DISABLED="1")
    subprocess.run(
        ["node", str(SOURCE / "node_modules/next/dist/bin/next"), "dev", "--webpack",
         "--hostname", "127.0.0.1", "--port", str(PORT)],
        cwd=RUNTIME,
        env=os.environ | settings,
        check=True,
    )


if __name__ == "__main__":
    {"prepare": build, "serve": serve}[sys.argv[1]]()
