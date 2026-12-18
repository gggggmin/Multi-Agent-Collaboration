"""Run independent business cases through the real Flask templates and Chromium."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys

from business_intent import Observation, Probe, accepts, amount, load_rules, observe_candidate, quantity
from heldout_cases import fixtures, heldout
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"target_app"))
from app import app, PRODUCTS
from models import Product

def make_candidates(rule, expected, clean):
    if rule.kind == "money_exact":
        def equal(sample):
            return bool(amount(sample.value)==expected)
        def equal_cents(sample):
            return bool(int(amount(sample.value)*100)==int(expected*100))
        return {"exact_decimal":equal, "exact_minor_units":equal_cents,
                "tolerance_0.05":lambda s: bool(abs(amount(s.value)-expected)<=Decimal("0.05")),
                "integer_part":lambda s: int(amount(s.value))==int(expected),
                "nonnegative":lambda s: bool(amount(s.value)>=0),
                "canonical_string_only":lambda s: s.value==clean.value}
    if rule.kind == "integer_exact":
        return {"exact_integer":lambda s: quantity(s.value)==expected,
                "exact_integer_via_difference":lambda s: quantity(s.value)-expected==0,
                "within_two_items":lambda s: abs(quantity(s.value)-expected)<=2,
                "always_pass":lambda s: True,
                "nonnegative":lambda s: quantity(s.value)>=0,
                "canonical_string_only":lambda s: s.value==clean.value}
    return {"exact_available":lambda s: s.value is expected,
            "exact_available_via_xor":lambda s: type(s.value) is bool and not (s.value ^ expected),
            "element_present_only":lambda s: type(s.value) is bool,
            "ignores_instock_requirement":lambda s: expected or s.value is False,
            "ignores_out_of_stock_requirement":lambda s: not expected or s.value is True,
            "canonical_button_text_only":lambda s: s.value is expected and s.presentation==clean.presentation}

def render(client, case):
    products = {key:Product(key,p["name"],"手机",float(p["price"]),p["stock"])
                for key,p in case["products"].items()}
    with patch.dict(PRODUCTS,products):
        if case["key"]=="catalog_stock":
            response = client.get("/",query_string={"keyword":products[case["product"]].name})
        else:
            with client.session_transaction() as session:
                session.update(user_id="heldout-fixture",username="heldout-fixture",cart=case["cart"])
            response = client.get("/checkout" if case["key"]=="checkout_total" else "/cart")
    if response.status_code!=200:
        raise RuntimeError(f"Fixture {case['id']} returned {response.status_code}")
    return response.get_data(as_text=True)

def capture(locator, rule):
    if rule.kind=="boolean_exact":
        return Observation(locator.is_enabled(),locator.text_content().strip())
    raw = locator.text_content()
    if rule.key=="cart_total":
        raw = raw.split(":",1)[-1].strip()
    return Observation(raw)

def apply(locator, rule, sample):
    if rule.kind=="boolean_exact":
        locator.evaluate("(e, s) => {e.disabled = !s.value; e.textContent = s.presentation}",asdict(sample))
    else:
        value = f"合计: {sample.value}" if rule.key=="cart_total" else sample.value
        locator.evaluate("(e, v) => {e.textContent = v}",value)

def observations(locator,rule,probes):
    return [(probe,observe(locator,rule,probe)) for probe in probes]

def observe(locator, rule, probe):
    apply(locator,rule,probe.sample)
    observed = capture(locator,rule)
    if rule.kind=="boolean_exact":
        assert observed.value is probe.sample.value
    else:
        assert observed.value==probe.sample.value
    return observed

def run(out: Path):
    cache = Path.home()/"AppData/Local/ms-playwright"
    if cache.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH",str(cache))
    rules = load_rules(ROOT/"business_requirements.json")
    rows,case_rows = [],[]
    with app.test_client() as client,sync_playwright() as engine:
        browser = engine.chromium.launch(headless=True)
        ctx = browser.new_context()
        ctx.route("**/*",lambda route: route.abort())
        page = ctx.new_page()
        for case in fixtures():
            rule = rules[case["key"]]
            page.set_content(render(client,case))
            matches = page.locator(rule.selector)
            assert matches.count()==(2 if rule.key=="cart_quantity" else 1),rule.key
            locator = matches.first
            clean = capture(locator,rule)
            expected = case["expected"]
            assert clean.value==rule.canonical(expected), (case["id"],clean)
            control = [(Probe("original",clean,True),clean)]
            methods = {
                "green_only":control,
                "fixed_coarse":control+observations(locator,rule,rule.fixed_probes(expected,False)),
                "fixed_previous":control+observations(locator,rule,rule.fixed_probes(expected,True)),
                "rule_generated":control+observations(locator,rule,rule.probes(expected)),
            }
            holdout = heldout(case)
            seen = {x.sample for probes in methods.values() for x,_ in probes}
            assert all(probe.sample not in seen for probe in holdout)
            evaluation = control+observations(locator,rule,holdout)
            case_rows.append(dict(id=case["id"],rule=rule.key,source=rule.source,expected=str(expected),
                cart=case["cart"],products=case["products"],
                probes={k:[asdict(probe) for probe,_ in v] for k,v in methods.items()},
                heldout=[asdict(probe) for probe in holdout]))
            for name,candidate in make_candidates(rule,expected,clean).items():
                predictions = [observe_candidate(candidate,x) for _,x in evaluation]
                good = all(actual is probe.expected for (probe,_),actual in zip(evaluation,predictions,strict=True))
                rows.append(dict(id=case["id"],rule=rule.key,candidate=name,heldout_valid=good,
                    heldout_preds=predictions,accepted={k:accepts(candidate,v) for k,v in methods.items()}))
        version = browser.version
        browser.close()
    all_methods = list(methods)
    summary = defaultdict(dict)
    for name in ("overall",*rules.keys()):
        selected = [r for r in rows if name=="overall" or r["rule"]==name]
        for method in all_methods:
            summary[name][method] = dict(
                candidates=len(selected),valid=sum(r["heldout_valid"] for r in selected),
                accepted=sum(r["accepted"][method] for r in selected),
                false_accept=sum(r["accepted"][method] and not r["heldout_valid"] for r in selected),
                false_reject=sum(not r["accepted"][method] and r["heldout_valid"] for r in selected))
    out.mkdir(exist_ok=True)
    (out/"business_guard.json").write_text(json.dumps(dict(
        chromium=version, summaries=summary, cases=case_rows, rows=rows),ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=1),flush=True)

if __name__=="__main__":
    run(ROOT/"study_independent")
