"""Compare flat evidence with parent structure for the same frozen cart tests."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys

from shared import HERE, M, archived_request, digest, read, save
from stress import PROMPT, open_live
from g_fixtures import launch, local_page, sync_playwright
from guard_m import measure

SOURCE = M / "stress"
OUTPUT = HERE / "structured_cart"
STRUCTURED = PROMPT.replace(
    "Only a flat list of visible elements is available [tag,first two classes,label or product link or text].",
    "The flat list is [tag,first two classes,label or product link or text]. The additional structure "
    "lists each visible element with its ancestors, nearest parent first. Use this evidence to bind "
    "each requested field to the correct product row. A crossed-out price is not the current price.",
)
HIERARCHY = r"""root => {
  const tag = el => [
    el.localName,
    [...el.classList].filter(c => /^[A-Za-z0-9_-]+$/.test(c)).slice(0, 12).join(' '),
  ];
  const rows = [];
  for (const el of root.querySelectorAll('a, button, h3, p, span')) {
    if (!el.getClientRects().length) continue;
    const href = el.getAttribute('href') || '';
    const link = /^\/us\/en\/products\/[a-z0-9-]+$/.test(href) ? href : '';
    const aria = el.getAttribute('aria-label') || '';
    const text = el.innerText.trim();
    if (!(link || (el.matches('button') && aria) || el.matches('h3')
          || /^(\d+|\$[0-9.,]+)$/.test(text))) continue;
    const parents = [];
    for (let p = el.parentElement; p && root.contains(p) && parents.length < 5; p = p.parentElement) {
      parents.push(tag(p));
    }
    rows.push([...tag(el), link || aria || text.slice(0, 90), parents]);
  }
  return rows.slice(0, 48);
}"""

def worker(files):
    with sync_playwright() as engine:
        browser = launch(engine)
        for path in files:
            output = OUTPUT / "measured" / path.name
            if output.exists():
                continue
            for attempt in range(2):
                page = local_page(browser)
                try:
                    job = read(path)
                    flat = open_live(page, job)
                    scope = "main" if job["family"] == "page3" else '[role="dialog"]'
                    hierarchy = page.locator(scope).first.evaluate(HIERARCHY)
                    fixture = dict(job, inventory=flat, hierarchy=hierarchy)
                    frozen = OUTPUT / "fixtures" / path.name
                    if frozen.exists():
                        fixture = read(frozen)
                    else:
                        save(frozen, fixture)
                    # Use the exact archived flat inventory in both arms.
                    request = dict(family=job["family"], target=job["product"]["name"],
                                   slug=job["product"]["slug"], price=job["gold"][0]["expected"],
                                   quantity="1", broken=job["broken"], inventory=job["inventory"],
                                   hierarchy=fixture["hierarchy"])
                    reply = archived_request("cart", STRUCTURED, request, 600)
                    patch = reply["result"].get("checks") if isinstance(reply["result"], dict) else None
                    record = dict(id=job["id"], hash=digest(fixture), request_id=reply["request_id"],
                                  model=reply["model"], patch=patch, tokens=reply["usage"]["total_tokens"])
                    save(OUTPUT / "patches" / path.name, record)
                    save(output, measure(page, job, record, browser.version))
                    print(job["id"], read(output)["independent"], flush=True)
                    break
                except Exception as exc:
                    print(path.stem, type(exc).__name__, str(exc).splitlines()[0][:120], flush=True)
                    if attempt:
                        raise
                finally:
                    page.context.close()
        browser.close()

if __name__ == "__main__":
    files = sorted((SOURCE / "fixtures").glob("*.json"))
    assert len(files) == 36
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, [files[i::4] for i in range(4)]))
    assert len(list((OUTPUT / "measured").glob("*.json"))) == 36
    save(OUTPUT / "frozen.json", {f.stem: digest(read(f)) for f in (OUTPUT / "fixtures").glob("*.json")})
