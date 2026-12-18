from decimal import Decimal
from pathlib import Path

from business_intent import accepts, amount, load_rules
from heldout_cases import fixtures, heldout

ROOT = Path(__file__).resolve().parents[1]
RULES = load_rules(ROOT/"business_requirements.json")

def test_money_contract_rejects_tolerance_and_preserves_equivalent_formats():
    rule = RULES["cart_total"]
    total = Decimal("2010.17")
    probes = rule.probes(total)
    measured = [(probe,probe.sample) for probe in probes]
    assert accepts(lambda o: amount(o.value)==total,measured)
    assert not accepts(lambda o: abs(amount(o.value)-total)<=Decimal("0.05"),measured)
    assert not accepts(lambda o: o.value==rule.canonical(total),measured)

def test_errors_cannot_count_as_a_detected_fault():
    negative = RULES["checkout_total"].probes(Decimal("2010.17"))[1]
    def invalid_candidate(observation):
        raise ValueError("invalid selector result")
    assert not accepts(invalid_candidate,[(negative,negative.sample)])

def test_inventory_contract_checks_both_states():
    rule = RULES["catalog_stock"]
    for state in [True,False]:
        assert accepts(lambda o: o.value is state,[(p,p.sample) for p in rule.probes(state)])
        assert not accepts(lambda o: True,[(p,p.sample) for p in rule.probes(state)])

def test_heldout_samples_have_distinct_observations():
    cases = list(fixtures())
    assert len({c["id"] for c in cases}) == len(cases) == 48
    for case in cases:
        rule = RULES[case["key"]]
        probes = rule.probes(case["expected"])+rule.fixed_probes(case["expected"],True)
        assert {p.sample for p in probes}.isdisjoint(p.sample for p in heldout(case))
        assert all({True,False}=={p.expected for p in scenarios} for scenarios in (rule.probes(case["expected"]),heldout(case)))
