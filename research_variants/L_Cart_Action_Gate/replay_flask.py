"""Replay J's scheduling after adding the validated cart action gate."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VARIANTS = HERE.parent
sys.path.insert(0, str(VARIANTS/"I_Business_Field_Gate"))
from adaptive import affinities
from experiment import compare, replay
from framework.rl.budgeted_healing import LLM, LOCAL_RULES, valid_repair
from framework.rl.contextual_healing_bandit import HealingStrategySelector


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prior_integrity():
    baseline = read(HERE/"baseline_sha256.json")
    changed = []
    for path, digest in baseline.items():
        item = VARIANTS/path
        if not item.is_file():
            changed.append(path)
            continue
        with item.open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest() != digest:
                changed.append(path)
    return dict(files=len(baseline), unchanged=len(baseline)-len(changed), changed=changed)


def main():
    torch.set_num_threads(1)
    j = read(VARIANTS/"J_Business_Requirements"/"results.json")
    i = read(VARIANTS/"I_Business_Field_Gate"/"results.json")
    source = VARIANTS/"Live_LLM_Hard_Healing"/"results_live_48.json"
    rows = read(source)["matrix"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == i["source_sha256"] == j["source_sha256"]

    cart_key = "F4_08_cart_delete_item"
    archive = read(HERE/"cart_action_results.json")["archive"]
    assert any(r["archive_passed"] and not r["accepted"] for r in archive)
    judge = deepcopy(j["judge"])
    assert judge[cart_key]["status"] == "unresolved"
    judge[cart_key] = dict(status="invalid", reason="archived fallback decrements rather than removing line")
    old = {}
    for row in rows:
        key = row["id"]
        original = row["outcomes"][LLM]
        accepted = valid_repair(original)
        if key in i["money_probes"]:
            accepted = accepted and i["money_probes"][key]["passed"]
        if key in j["evaluations"]:
            accepted = accepted and j["evaluations"][key]["passed"]
        old[key] = (original["target_passed"] is True, accepted)
    assert old[cart_key] == (True, True)
    new = dict(old, **{cart_key: (True, False)})

    tasks = [{k: row[k] for k in ("id","family","source","diagnosis","contract")} for row in rows]
    encoder = HealingStrategySelector(allow_llm=True)
    features = [encoder.context(row["diagnosis"],row["source"],1+bool(LOCAL_RULES.get(row["diagnosis"]["category"])))
                for row in tasks]
    similarities = affinities(tasks)
    trials = []
    for seed in range(50):
        indices = list(range(len(tasks)))
        random.Random(seed).shuffle(indices)
        ordered = [tasks[p] for p in indices]
        observed = [features[p] for p in indices]
        kernel = similarities[np.ix_(indices,indices)]
        result = {}
        for suffix in ("off","adaptive"):
            adaptive = suffix == "adaptive"
            prev = replay(ordered, observed, kernel, old, adaptive, seed)
            assert prev == j["traces"][seed]["field_"+suffix]
            result["old_"+suffix] = prev
            result["field_"+suffix] = replay(ordered, observed, kernel, new, adaptive, seed)
        trials.append(result)
    summary = compare(trials, judge)
    payload = dict(source_sha256=j["source_sha256"], change=cart_key, metrics=summary,
                   traces=trials, versions=prior_integrity())
    (HERE/"flask_action_replay.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary[24],ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
