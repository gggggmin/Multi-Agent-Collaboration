"""Freeze and verify prior SHA-256 manifest for Z5_Spree_LongBudget_Confirmation."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent


def manifest():
    return {
        f.relative_to(VARIANTS).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(VARIANTS.rglob("*"))
        if f.is_file() and HERE not in f.parents and "__pycache__" not in f.parts
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    path = HERE / "prior_sha256.json"
    if mode == "freeze":
        if not path.exists():
            path.write_text(json.dumps(manifest(), indent=2), encoding="utf-8")
        print("Frozen", len(json.loads(path.read_text(encoding="utf-8"))), "files")
    else:
        before = json.loads(path.read_text(encoding="utf-8"))
        after = manifest()
        bad = [k for k, v in before.items() if after.get(k) != v]
        assert not bad, f"Mismatch: {bad[:5]}"
        print(len(before), "historical files verified intact.")
