"""Independent fixture setup and perturbations for evaluation, with explicit oracle outcomes."""
from decimal import Decimal
import random
from business_intent import Observation, Probe

SEED = 543012

def fixtures():
    rng = random.Random(SEED)
    for key in ("cart_total","cart_quantity","checkout_total","catalog_stock"):
        for index in range(12):
            identity = f"{key}-{index+1:02d}"
            p,q = (identity+"-a",identity+"-b")
            price_a = Decimal(rng.randrange(110000,280000))/100
            price_b = Decimal(rng.randrange(15000,90000))/100
            available = key != "catalog_stock" or index % 2 == 1
            product_data = {p:dict(name=f"Heldout {identity} A",price=str(price_a),stock=9+index if available else 0),
                            q:dict(name=f"Heldout {identity} B",price=str(price_b),stock=12)}
            cart = {p:rng.randrange(2,7),q:rng.randrange(1,3)}
            total = price_a * cart[p] + price_b * cart[q]
            if key == "catalog_stock":
                value = available
            else:
                value = cart[p] if key == "cart_quantity" else total
            yield dict(id=identity,key=key,product=p,cart=cart,expected=value,products=product_data)

def heldout(case):
    expected = case["expected"]
    if case["key"] in {"cart_total","checkout_total"}:
        key = case["key"]
        offset = Decimal("0.03") if key == "cart_total" else Decimal("0.04")
        return [
            Probe("currency_only",Observation(f"￥{expected:.2f}"),True),
            Probe("grouping_only",Observation(f"¥{expected:,.2f}"),True),
            Probe("undercharge",Observation(f"¥{expected-offset:.2f}"),False),
            Probe("overcharge",Observation(f"¥{expected+Decimal('0.02'):.2f}"),False),
        ]
    if case["key"] == "cart_quantity":
        return [
            Probe("zero_padding",Observation(f"0{expected}"),True),
            Probe("two_missing",Observation(str(expected-2)),False),
            Probe("two_extra",Observation(str(expected+2)),False),
        ]
    return [
        Probe("new_button_text",Observation(expected,"重新设计的商品按钮"),True),
        Probe("change_status_and_label",Observation(not expected,"状态更新"),False),
    ]
