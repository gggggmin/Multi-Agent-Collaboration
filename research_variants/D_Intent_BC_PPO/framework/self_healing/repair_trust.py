"""Repair trust: tell a genuine repair apart from a spurious pass.

A repair that turns a failing script green can be spurious: the patch deletes
or trivialises the very assertion that was failing.  Plain "target passed"
accounting counts such patches as successes.  This module scores a patch from
independently observable evidence and flags spurious passes.

Evidence used (all deterministic, no LLM involved):
  * target retest result
  * independent regression result (None = not run)
  * assertion preservation: number of ``assert`` / ``expect(...)`` statements
    must not decrease, and no assertion may become a constant truth
  * edit size: a repair should touch a small, local region
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher
from typing import Dict, Optional


def _is_expect_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
    return name == "expect"


def _is_trivial_assert(node: ast.Assert) -> bool:
    test = node.test
    return isinstance(test, ast.Constant) and bool(test.value)


def assertion_profile(source: str) -> Optional[Dict[str, int]]:
    """Count assertions; ``None`` when the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    expects = [n for n in ast.walk(tree) if _is_expect_call(n)]
    return {
        "assertions": len(asserts) + len(expects),
        "trivial": sum(_is_trivial_assert(n) for n in asserts),
    }


def changed_line_count(before: str, after: str) -> int:
    a, b = before.splitlines(), after.splitlines()
    changed = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b).get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


@dataclass(frozen=True)
class RepairAssessment:
    trust: float
    spurious: bool
    target_passed: bool
    regression_passed: Optional[bool]
    deleted_assertions: int
    trivial_assertions_added: int
    changed_lines: int

    def to_dict(self) -> Dict:
        return asdict(self)


def assess_repair(
    broken_source: str,
    patched_source: Optional[str],
    *,
    target_passed: bool,
    regression_passed: Optional[bool] = None,
    max_local_edit: int = 2,
) -> RepairAssessment:
    """Score a patch in [0, 1]; spurious passes are forced to 0.

    trust = 1
            - 0.4 if the independent regression failed
            - 0.2 if the regression was not run
            - 0.1 per changed line beyond ``max_local_edit`` (capped at 0.3)
    A patch that does not pass the target, or that is spurious, scores 0.
    """
    if patched_source is None or not target_passed:
        return RepairAssessment(0.0, False, bool(target_passed), regression_passed, 0, 0, 0)

    before = assertion_profile(broken_source)
    after = assertion_profile(patched_source)
    if before is None or after is None:
        deleted, trivial = 0, 0
        unparsable = True
    else:
        unparsable = False
        deleted = max(before["assertions"] - after["assertions"], 0)
        trivial = max(after["trivial"] - before["trivial"], 0)
    changed = changed_line_count(broken_source, patched_source)
    spurious = deleted > 0 or trivial > 0 or unparsable

    if spurious:
        trust = 0.0
    else:
        trust = 1.0
        if regression_passed is False:
            trust -= 0.4
        elif regression_passed is None:
            trust -= 0.2
        trust -= min(0.1 * max(changed - max_local_edit, 0), 0.3)
    return RepairAssessment(
        round(max(trust, 0.0), 4), spurious, True, regression_passed, deleted, trivial, changed
    )
