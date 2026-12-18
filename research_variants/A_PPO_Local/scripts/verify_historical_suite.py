"""Rerun the stored Flask/Playwright suite and save pytest evidence."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from verify_project import ROOT, TARGET_APP, wait_for_health


SUITE = ROOT / "artifacts/generated/historical/output_agent_report_80_e2e"


def prepare_corrected_suite(out):
    suite = out / "corrected_suite"
    shutil.copytree(SUITE, suite, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    path = suite / "test_cart.py"
    text = path.read_text(encoding="utf-8")
    old_assertion = '    _assert_text(page, "小计")'
    if text.count(old_assertion) != 1:
        raise RuntimeError("Expected one known subtotal label assertion in the historical suite")
    # With two units, the monetary subtotal differs from the unit price.
    new_assertions = '''
    _add_product(page, "p001")
    card = page.locator(".card").filter(has_text="华为MateBook X Pro")
    expect(card.get_by_text("2", exact=True)).to_be_visible()
    expect(card.get_by_text("¥8999.00", exact=True)).to_be_visible()
    expect(card.get_by_text("¥17998.00", exact=True)).to_be_visible()
'''.strip("\n")
    path.write_text(text.replace(old_assertion, new_assertions), encoding="utf-8")
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fix-cart-subtotal", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    suite = prepare_corrected_suite(out) if args.fix_cart_subtotal else SUITE
    with (out / "flask.log").open("w", encoding="utf-8") as server_log:
        server = subprocess.Popen(
            [sys.executable, "-m", "flask", "--app", "app", "run",
             "--host", "127.0.0.1", "--port", "5000"],
            cwd=TARGET_APP, stdout=server_log, stderr=subprocess.STDOUT,
        )
        try:
            wait_for_health("http://127.0.0.1:5000/health")
            if server.poll() is not None:
                raise RuntimeError("Could not start the verification server")
            cmd = [
                sys.executable, "-X", "utf8", "-m", "pytest", str(suite),
                "-q", "-p", "no:cacheprovider", "--tb=short",
                f"--junitxml={out / 'junit.xml'}",
            ]
            with (out / "pytest.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    print((out / "pytest.log").read_text(encoding="utf-8")[-3500:])
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
