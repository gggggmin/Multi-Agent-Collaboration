
from urllib.parse import quote

def check(page):
    sample = {"query": 'MateBook', "expected": '华为MateBook X Pro'}
    page.goto('http://127.0.0.1:5000' + "/?keyword=" + quote(sample["query"]))
    page.goto('http://127.0.0.1:5000')
    page.evaluate("""() => setTimeout(() => {
        const signal = document.createElement('span');
        signal.id = 'test-ready';
        signal.textContent = 'Ready';
        document.body.appendChild(signal);
    }, 180) && undefined""")
    page.locator("#test-ready").wait_for(timeout=1000)
    page.locator("input[name='keyword']").fill(sample["query"])
    page.locator("button[type='submit']").click()
    product = page.get_by_text(sample["expected"], exact=True)
    product.wait_for(timeout=1000)
    assert product.is_visible()
    assert page.locator("input[name='keyword']").input_value() == sample["query"]


def test_controlled_locator(page):
    check(page)
