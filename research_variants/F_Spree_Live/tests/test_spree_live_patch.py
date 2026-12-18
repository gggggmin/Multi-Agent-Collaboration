"""Regression tests for experiment parameters and probe controls."""
from decimal import Decimal
from spree_cases import scenarios
from spree_live_gate import compile_probes,independent_samples,money,check_patch

def test_fixture_ids_are_unique_and_frozen():
    rows=list(scenarios())
    assert len(rows)==28
    assert len({r["id"] for r in rows})==28
    assert set(r["family"] for r in rows)=={"cart","catalog","product","account"}
    assert len({(r["route"],r["setup"],r["reference"]["selector"]) for r in rows})==28
    for c in rows:
        assert c["broken"]!=c["reference"]

def test_currency_probes_change_one_minor_unit():
    probes=compile_probes("money","49.99")
    negative=[money(value) for _,_,value,expected in probes if not expected]
    assert negative==[Decimal("49.98"),Decimal("50.00")]
    assert set(negative).isdisjoint(money(v) for _,_,v,expected in independent_samples("money","49.99") if not expected)

def test_unsupported_patch_cannot_access_page():
    class Page:
        def locator(self,selector):
            raise AssertionError("unexpected selector")
    page=Page()
    for patch in (None,{},{"read":[],"assert":"exact"},{"read":"code","assert":"exact"},
                  {"read":"text","assert":"exists","selector":"xpath=//html"},
                  {"read":"text","assert":"exact","selector":"h1 >> xpath=//div"}):
        assert check_patch(page,patch) is None
