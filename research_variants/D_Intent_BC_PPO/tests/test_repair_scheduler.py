from framework.rl.budgeted_healing import (
    POLICIES,
    repair_batch,
    target_only_valid,
    valid_repair,
)
from framework.self_healing.repair_trust import assess_repair

BROKEN = (
    "def check(page):\n"
    "    target = page.locator('a')\n"
    "    assert not target.is_visible()\n"
)


def test_deleting_the_assertion_is_spurious():
    patched = "def check(page):\n    target = page.locator('a')\n"
    a = assess_repair(BROKEN, patched, target_passed=True, regression_passed=True)
    assert a.spurious and a.trust == 0.0 and a.deleted_assertions == 1


def test_constant_true_assertion_is_spurious():
    patched = BROKEN.replace("assert not target.is_visible()", "assert True")
    a = assess_repair(BROKEN, patched, target_passed=True, regression_passed=True)
    assert a.spurious and a.trivial_assertions_added == 1


def test_genuine_local_fix_is_trusted():
    patched = BROKEN.replace("assert not", "assert")
    a = assess_repair(BROKEN, patched, target_passed=True, regression_passed=True)
    assert not a.spurious and a.trust == 1.0


def test_missing_regression_lowers_trust():
    patched = BROKEN.replace("assert not", "assert")
    a = assess_repair(BROKEN, patched, target_passed=True, regression_passed=None)
    assert 0 < a.trust < 1.0


def test_spurious_result_is_not_valid_repair():
    check = {"target_passed": True, "contract_preserved": True,
             "regression_passed": True, "spurious": True}
    assert not valid_repair(check)
    assert target_only_valid(check)


def _tasks(n=12):
    return [
        {"family": f"f{i % 3}", "diagnosis": {"category": "assertion"}, "source": "x\n" * (5 + i)}
        for i in range(n)
    ]


def test_all_policies_respect_budget_and_pair_on_outcomes():
    tasks = _tasks()
    ok_family = {"f0"}

    def evaluate(task, arm):
        ok = task["family"] in ok_family
        return {"target_passed": ok, "contract_preserved": ok, "regression_passed": ok}

    for policy in POLICIES:
        run = repair_batch(tasks, evaluate, 4, policy=policy)
        assert run["llm_calls"] == 4
        assert run["valid_repairs"] <= 4


def test_transfer_prefers_family_that_just_succeeded():
    tasks = _tasks(12)

    def evaluate(task, arm):
        ok = task["family"] == "f2"
        return {"target_passed": ok, "contract_preserved": ok, "regression_passed": ok}

    fifo = repair_batch(tasks, evaluate, 4, policy="fifo")["valid_repairs"]
    transfer = repair_batch(tasks, evaluate, 4, policy="transfer")["valid_repairs"]
    assert transfer >= fifo
