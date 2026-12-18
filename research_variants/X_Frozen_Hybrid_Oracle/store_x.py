"""Prepare an isolated Spree checkout with test-only presentation variants."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"S_Application_Mutations"))
import prepare_store as source

source.RUNTIME=source.ROOT/"tmp"/"spree_mutation_x"
source.PORT=3015
source.CHECKOUT_PATCH="""
  const controls = await headers();
  const fault = controls.get("x-local-study-fault") ?? "";
  const previous = controls.get("x-local-study-previous") ?? "";
  const money = (value: number) => "$" + value.toFixed(2);
  let presentedCart = cartData;
  if (cartData) {
    const addr = cartData.shipping_address;
    const email = cartData.email ?? "";
    const adjustment = (value: string, d: number) => Number(value) + d;
    if (fault === "x-good-phone" && addr?.phone) {
      const x = addr.phone.replace(/\\D/g,"");
      presentedCart = {...cartData,shipping_address:{...addr,phone:"(" + x.slice(0,3) + ") " + x.slice(3,6) + "-" + x.slice(6)}};
    } else if (fault === "x-good-email-domain" && email.includes("@")) {
      const [name,host] = email.split("@");
      presentedCart = {...cartData,email:name + "@" + host.toUpperCase()};
    } else if (fault === "x-good-money") {
      const format = (v: string) => v?.replace("$","USD ");
      presentedCart = {...cartData,display_total:format(cartData.display_total),display_item_total:format(cartData.display_item_total),
         display_delivery_total:format(cartData.display_delivery_total),display_tax_total:format(cartData.display_tax_total)};
    } else if (fault === "x-good-rate-reorder") {
      presentedCart = {...cartData,fulfillments:cartData.fulfillments?.map(f=>({...f,delivery_rates:[...f.delivery_rates].reverse()}))};
    } else if (fault === "x-good-rate-label") {
      presentedCart = {...cartData,fulfillments:cartData.fulfillments?.map(f=>({...f,delivery_rates:f.delivery_rates.map(r=>({...r,name:r.name+"  "}))}))};
    } else if (fault === "x-contact-blank") {
      presentedCart = {...cartData,email:""};
    } else if (fault === "x-contact-phone" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,phone:"2125550000"}};
    } else if (fault === "x-contact-phone-short" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,phone:addr.phone?.slice(0,-1) ?? ""}};
    } else if (fault === "x-contact-stale") {
      presentedCart = {...cartData,email:previous};
    } else if (fault === "x-contact-domain") {
      presentedCart = {...cartData,email:email.split("@")[0]+"@wrong-domain.test"};
    } else if (fault === "x-contact-lost-street" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,address1:""}};
    } else if (fault === "x-address-no-city" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,city:""}};
    } else if (fault === "x-address-name" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,first_name:"Other"}};
    } else if (fault === "x-address-stale-zip" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,postal_code:previous}};
    } else if (fault === "x-address-lost-apt" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,address2:""}};
    } else if (fault === "x-address-zip-city" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,postal_code:previous,city:"Albany"}};
    } else if (fault === "x-address-phone" && addr) {
      presentedCart = {...cartData,shipping_address:{...addr,phone:"2125550000"}};
    } else if (fault === "x-rate-stale" || fault === "x-rate-wrong-totals") {
      presentedCart = {...cartData,fulfillments:cartData.fulfillments?.map(f=>({...f,
         delivery_rates:f.delivery_rates.map((r,i)=>({...r,selected:i===0}))}))};
      if (fault === "x-rate-wrong-totals") {
        presentedCart = {...presentedCart,display_delivery_total:money(0),
          display_total:money(adjustment(cartData.total,-Number(cartData.delivery_total)))};
      }
    } else if (fault === "x-rate-charge") {
      presentedCart = {...cartData,display_delivery_total:money(adjustment(cartData.delivery_total,2.19))};
    } else if (fault === "x-rate-quoted-price") {
      presentedCart = {...cartData,fulfillments:cartData.fulfillments?.map(f=>({...f,
          delivery_rates:f.delivery_rates.map(r=>r.selected?{...r,display_cost:money(Number(r.display_cost.replace(/[^0-9.]/g,""))+9.11)}:r)}))};
    } else if (fault === "x-rate-double") {
      presentedCart = {...cartData,display_delivery_total:money(Number(cartData.delivery_total)*2),
          display_total:money(adjustment(cartData.total,Number(cartData.delivery_total)))};
    } else if (fault === "x-rate-tax") {
      presentedCart = {...cartData,tax_total:(Number(cartData.tax_total)+4.93).toFixed(2),
          display_tax_total:money(adjustment(cartData.tax_total,4.93))};
    }
  }
"""

if __name__=="__main__":
    if sys.argv[1]=="prepare":
        source.build()
    elif sys.argv[1]=="serve":
        source.serve()
