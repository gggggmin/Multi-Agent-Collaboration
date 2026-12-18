"""Collect at most one real, structured DeepSeek response per frozen fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from g_fixtures import DATA, digest, read, save
from live_llm import client


def request(job, model):
    api, _ = client()
    payload = {
        "route": job["route"],
        "target": job["product"]["name"],
        "target_slug": job["product"]["slug"],
        "expected_amount_usd": job["product"]["price"],
        "template": job["family"],
        "broken_checks": job["broken"],
        "visible_elements": job["inventory"],
    }
    answer = api.chat.completions.create(
        model=model, temperature=0, max_tokens=700,
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}},
        messages=[
            {"role": "system", "content": (
                "Repair two Playwright checks on a local demo storefront. Return a single JSON "
                "object with a checks list in this order: target product full title; that exact "
                "product's USD amount. Both values must be exact; unrelated products may be "
                "inserted or reordered. Preserve the target field and business expectation. "
                "Each check has selector (CSS), read (text or money), assert (exact), expected "
                "(amount as a decimal string without currency). Optional index is zero based. "
                "The visible element inventory rows are [tag.classes, visible text or link/alt, "
                "parent tag.classes, grandparent tag.classes]. Do not return JavaScript or Python."
            )},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    raw = answer.choices[0].message.content
    try:
        patch = json.loads(raw).get("checks")
    except (AttributeError, TypeError, ValueError):
        patch = None
    return {
        "id": job["id"], "fixture_hash": digest(job), "patch": patch, "request_id": answer.id,
        "model": answer.model, "usage": answer.usage.model_dump() if answer.usage else {},
        "response": raw,
    }


def run(model, limit, selected_case=None):
    fixtures = sorted((DATA / "fixtures").glob("*.json"))
    if selected_case:
        fixtures = [fixture for fixture in fixtures if fixture.stem == selected_case]
        limit = 1
    if not 0 < limit <= len(fixtures):
        raise ValueError(f"requested {limit}, only {len(fixtures)} validated fixtures available")
    # Schedule fixed file names, independent of previous model responses.
    selected = fixtures[:limit]

    def collect(path):
        job = read(path)
        out = DATA / "replies" / path.name
        if out.exists():
            previous = read(out)
            if previous["fixture_hash"] != digest(job):
                raise ValueError(f"Archived reply hash mismatch: {path.stem}")
            return
        try:
            reply = request(job, model)
            save(out, reply)
        except Exception as error:
            print(job["id"], "failed", type(error).__name__,
                  str(getattr(error, "status_code", "")), flush=True)
            return
        print(job["id"], "recorded", flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect, selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--case")
    args = parser.parse_args()
    run(args.model, args.limit, args.case)
