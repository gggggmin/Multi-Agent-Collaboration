"""Compile structured business requirements into positive and negative browser probes."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Iterable
import json
import re

CENT = Decimal("0.01")
MONEY = re.compile(r"[¥￥](-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\.[0-9]{2})")
INTEGER = re.compile(r"[0-9]+")

@dataclass(frozen=True)
class Observation:
    value: str | bool
    presentation: str = ""

@dataclass(frozen=True)
class Probe:
    name: str
    sample: Observation
    expected: bool

@dataclass(frozen=True)
class Rule:
    key: str
    kind: str
    selector: str
    description: str
    source: str

    def canonical(self, expected: Decimal | int | bool) -> str | bool:
        if self.kind == "money_exact":
            if not isinstance(expected, Decimal) or not expected.is_finite() or expected != expected.quantize(CENT):
                raise ValueError("Expected exact money in whole minor units")
            return f"¥{expected:.2f}"
        if self.kind == "integer_exact":
            if type(expected) is not int or expected < 1:
                raise ValueError("Expected a positive item quantity")
            return str(expected)
        if self.kind == "boolean_exact" and type(expected) is bool:
            return expected
        raise ValueError(f"Unsupported rule or fixture value: {self.kind}")

    def probes(self, expected: Decimal | int | bool) -> list[Probe]:
        canonical = self.canonical(expected)
        if self.kind == "money_exact":
            return [
                Probe("currency_format_equivalent", Observation(f"￥{expected:,.2f}"), True),
                Probe("below_by_one_cent", Observation(f"¥{expected - CENT:.2f}"), False),
                Probe("above_by_one_cent", Observation(f"¥{expected + CENT:.2f}"), False),
            ]
        if self.kind == "integer_exact":
            return [
                Probe("quantity_whitespace_equivalent", Observation(f" {expected} "), True),
                Probe("one_item_missing", Observation(str(expected - 1)), False),
                Probe("one_item_extra", Observation(str(expected + 1)), False),
            ]
        return [
            Probe("equivalent_button_label", Observation(canonical,"可购买" if expected else "售罄"), True),
            Probe("availability_inverted", Observation(not expected), False),
        ]

    def fixed_probes(self, expected, previous_granularity: bool) -> list[Probe]:
        self.canonical(expected)
        if self.kind == "money_exact":
            deltas = [Decimal("100.00")]
            if previous_granularity:
                deltas.append(Decimal("0.50"))
            return [Probe(f"fixed_amount_{delta}",Observation(f"¥{expected+delta:.2f}"),False) for delta in deltas]
        if self.kind == "integer_exact":
            return [Probe("fixed_quantity_plus_five",Observation(str(expected+5)),False)]
        return [Probe("fixed_availability",Observation(not expected),False)]

def load_rules(path: Path) -> dict[str,Rule]:
    raw = json.loads(path.read_text(encoding="utf8"))
    kinds = {"money_exact","integer_exact","boolean_exact"}
    result = {}
    for value in raw:
        rule = Rule(**value)
        if rule.key in result or rule.kind not in kinds or not rule.selector or not rule.source:
            raise ValueError(f"Invalid requirement {rule.key}")
        result[rule.key] = rule
    return result

def amount(value: str | bool) -> Decimal:
    match = MONEY.fullmatch(value.strip()) if isinstance(value,str) else None
    if not match:
        raise ValueError(f"Invalid money: {value!r}")
    return Decimal(match[1].replace(",",""))

def quantity(value: str | bool) -> int:
    if not isinstance(value,str) or not INTEGER.fullmatch(value.strip()):
        raise ValueError(f"Invalid quantity: {value!r}")
    return int(value)

def observe_candidate(candidate: Callable[[Observation],bool], sample: Observation) -> bool | None:
    try:
        outcome = candidate(sample)
    except (ValueError, TypeError, InvalidOperation):
        return None
    return outcome if type(outcome) is bool else None

def accepts(candidate: Callable[[Observation],bool], observed: Iterable[tuple[Probe,Observation]]) -> bool:
    # Errors do not count as successful detection of negative probes.
    return all(observe_candidate(candidate,sample) is probe.expected for probe,sample in observed)
