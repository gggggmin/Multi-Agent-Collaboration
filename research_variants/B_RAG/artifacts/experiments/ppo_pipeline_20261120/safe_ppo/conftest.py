"""Pytest fixtures for generated Playwright tests."""
import pytest
import urllib.request
from playwright.sync_api import sync_playwright


def pytest_configure(config):
    config.addinivalue_line("markers", "positive: positive-path generated cases")
    config.addinivalue_line("markers", "negative: negative-path generated cases")
    config.addinivalue_line("markers", "boundary: boundary-value generated cases")
    config.addinivalue_line("markers", "general: generic generated cases")
    config.addinivalue_line("markers", "test_id(id): source test case id")


@pytest.fixture
def page():
    try:
        urllib.request.urlopen("http://localhost:5000/test/reset", timeout=2).read()
    except Exception:
        pass
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()
        try:
            yield page
        finally:
            context.close()
            browser.close()
