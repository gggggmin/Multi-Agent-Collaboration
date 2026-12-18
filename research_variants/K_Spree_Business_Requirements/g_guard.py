"""J-style business field binding and separate held-out Spree probes."""
from decimal import Decimal
from playwright.sync_api import Error
from spree_live_gate import check_patch
from run_spree_live import frozen_page


def reference(job):
    return [
        dict(selector=job["gold"]["name"], read="text", assert_="exact", expected=job["product"]["name"]),
        dict(selector=job["gold"]["price"], read="money", assert_="exact", expected=job["product"]["price"]),
    ]


def checks_of_reference(job):
    checks = reference(job)
    for check in checks:
        check["assert"] = check.pop("assert_")
    return checks


def execute(page, checks):
    if not isinstance(checks, list) or not 1 <= len(checks) <= 4:
        return None
    outcomes = [check_patch(page, check) for check in checks]
    return False if False in outcomes else None if None in outcomes else True


def connected_fields(page, job, patch):
    if not isinstance(patch, list) or len(patch) != 2:
        return False
    for candidate, gold in zip(patch, checks_of_reference(job)):
        if not isinstance(candidate, dict) or candidate.get("read") != gold["read"]:
            return False
        if candidate.get("assert") != "exact" or check_patch(page, candidate) is not True:
            return False
        selected = page.locator("css=" + candidate["selector"])
        if candidate.get("index") is not None:
            selected = selected.nth(candidate["index"])
        anchor = page.locator(gold["selector"]).element_handle(timeout=1000)
        try:
            if not selected.evaluate("(node, field) => field.contains(node)", anchor, timeout=1000):
                return False
        finally:
            anchor.dispose()
    return True


MUTATION = """({body, op, name, amount, slot}) => {
    document.body.innerHTML = body;
    const title = document.querySelector('[data-k-name]');
    const price = document.querySelector('[data-k-price]');
    const row = document.querySelector('[data-k-row]');
    if (!title || !price || !row) return false;
    if (op === 'name') title.textContent = name;
    if (op === 'price' || op === 'format') price.textContent = amount;
    if (op === 'distractor') {
      if (row === title) {
        const other = document.createElement('aside');
        const label = document.createElement('h2');
        const amountLabel = document.createElement('span');
        label.textContent = name;
        amountLabel.textContent = amount;
        other.append(label, amountLabel);
        row.insertAdjacentElement(slot === 0 ? 'beforebegin' : 'afterend', other);
      } else {
        const copy = row.cloneNode(true);
        copy.querySelector('[data-k-name]').textContent = name;
        copy.querySelector('[data-k-price]').textContent = amount;
        for (const el of [copy, ...copy.querySelectorAll('*')]) {
          el.removeAttribute('id');
          for (const field of ['name','price','row']) el.removeAttribute('data-k-'+field);
          if (el.matches('a')) el.setAttribute('href', '/us/en/products/local-decoy-' + slot);
          if (el.matches('img')) el.setAttribute('alt', name);
          if (el.matches('button[aria-label^="Remove "]')) el.setAttribute('aria-label', 'Remove '+name);
        }
        row.insertAdjacentElement(slot === 0 ? 'beforebegin' : 'afterend', copy);
      }
    }
    if (op === 'reorder') {
      if (row !== title && row.nextElementSibling) row.parentElement.append(row);
      else if (row !== title && row.previousElementSibling) row.parentElement.prepend(row);
      else title.textContent = ' ' + title.textContent + ' ';
    }
    return true;
}"""


def measure(page, job, reply, version):
    gold = checks_of_reference(job)
    assert execute(page, gold) is True
    patch = reply["patch"]
    clean = execute(page, patch)
    bound = connected_fields(page, job, patch) if clean is True else False
    for field, selector in {**job["gold"], "row": job["row"]}.items():
        page.locator(selector).evaluate("(node, field) => node.setAttribute('data-k-'+field, '')", field)
    snapshot = frozen_page(page.context, page)
    body = snapshot.locator("body").evaluate("node => node.innerHTML")
    amount = Decimal(job["product"]["price"])
    name = job["product"]["name"]
    gate = [
        ("cents_increment", "price", False, name, "$"+f"{amount + Decimal('.01'):.2f}", 0),
        ("different_model_suffix", "name", False, name+" Plus", "", 0),
        ("unrelated_item_first", "distractor", True, "Independent accessory", "$87.15", 0),
    ]
    heldout = [
        ("cents_decrement", "price", False, name, "$"+f"{amount - Decimal('.03'):.2f}", 1),
        ("different_model_prefix", "name", False, "Updated "+name, "", 1),
        ("different_item_last", "distractor", True, "Travel add-on", "$129.23", 1),
        ("sibling_reordering_or_single_item_whitespace", "reorder", True, name, "", 1),
        ("equivalent_currency_format", "format", True, name, "US$"+f"{amount:,.2f}", 1),
    ]
    weak = [dict(gold[0], **{"assert":"contains"}), dict(gold[1], **{"assert":"tolerance","tolerance":"0.05"})]
    records = {}
    for prefix, probes in (("gate", gate), ("heldout", heldout)):
        entries = []
        for label, op, expected, new_name, new_amount, slot in probes:
            assert snapshot.evaluate(MUTATION, dict(body=body, op=op, name=new_name, amount=new_amount, slot=slot))
            assert execute(snapshot, gold) is expected, (job["id"], label)
            entries.append(dict(label=label, expected=expected, candidate=execute(snapshot, patch),
                                weak_control=execute(snapshot, weak)))
        records[prefix] = entries
    snapshot.close()
    gate_passed = clean is True and bound and all(r["candidate"] is r["expected"] for r in records["gate"])
    if clean is not True:
        independent = "execution_failure" if clean is False else "uncertain"
    elif any(r["candidate"] is not None and r["candidate"] is not r["expected"] for r in records["heldout"]):
        independent = "invalid"
    elif all(r["candidate"] is r["expected"] for r in records["heldout"]):
        independent = "supported"
    else:
        independent = "uncertain"
    return dict(id=job["id"], browser=version, request_id=reply["request_id"], clean=clean,
                bound=bound, gate_passed=gate_passed, independent=independent, probes=records)
