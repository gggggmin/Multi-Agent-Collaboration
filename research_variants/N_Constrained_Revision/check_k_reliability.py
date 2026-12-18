"""Run the conservative policy on K candidates, using the original K features."""
import sys

from shared import HERE, M, digest, read
from conservative_sharing import compare

sys.path.insert(0, str(HERE.parent / "L_Cart_Action_Gate"))
from spree_sensitivity import model_inputs

root = HERE.parent / "K_Spree_Business_Requirements" / "study_complex"
jobs = {f.stem: read(f) for f in sorted((root / "fixtures").glob("*.json"))}
data = {}
for key, job in jobs.items():
    patch, outcome = (read(root / part / (key + ".json")) for part in ("replies", "measured"))
    assert patch["fixture_hash"] == digest(job) and patch["request_id"] == outcome["request_id"]
    data[key] = dict(j=job, p=dict(tokens=patch["usage"]["total_tokens"]),
                     r=dict(outcome, gate=outcome["gate_passed"]))
compare("K_archive", data, model_inputs(jobs), read(M / "K_extra.json"))
