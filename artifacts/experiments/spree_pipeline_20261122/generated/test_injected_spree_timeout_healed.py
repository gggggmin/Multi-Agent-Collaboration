
from urllib.parse import quote

def check(page):
    config = {"route": '/products'}
    page.goto('http://127.0.0.1:3001/us/en' + quote(config["route"]), wait_until="domcontentloaded")
    target = page.locator('a[href*="/products/"]').first
    page.evaluate("""() => {
        const note = document.createElement('div');
        note.id = 'thesis-ready'; note.textContent = 'Ready';
        note.hidden = true; document.body.appendChild(note);
        setTimeout(() => { note.hidden = false; }, 180);
    }""")
    page.locator("#thesis-ready").wait_for(timeout=1000)
    target.wait_for(timeout=10000)
    assert target.is_visible()


def test_injected_spree_timeout(page):
    check(page)
