"""CNY validation using a trusted field contract and a read-only candidate selector."""
from dataclasses import dataclass
from decimal import Decimal
from html import escape
import re

from playwright.sync_api import Error

FIELD_NAMES = frozenset({"cart-total", "order-total"})
CNY_AMOUNT = re.compile(r"[¥￥]\s*((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2})")
FLASK_ANCHORS = {
    "cart-total": 'div[style*="text-align:right"] > p',
    "order-total": 'div:has(> span:text-is("合计")) > span:nth-child(2)',
}
TOTAL_LABEL = re.compile(r"^合计\s*[:：]\s*")


def currency_value(text):
    """Accept an entire CNY amount, with optional grouping and surrounding space."""
    match = CNY_AMOUNT.fullmatch(text.strip())
    return Decimal(match[1].replace(",", "")) if match else None


@dataclass(frozen=True)
class MoneyContract:
    field: str
    expected: Decimal
    page_schema: str = "field-markers"

    def __post_init__(self):
        if self.field not in FIELD_NAMES:
            raise ValueError("Unsupported trusted business field")
        if self.page_schema not in {"field-markers", "flask-shop"}:
            raise ValueError("Unsupported page schema")
        if not self.expected.is_finite() or self.expected < 0 or self.expected.as_tuple().exponent != -2:
            raise ValueError("Expected field value must be nonnegative and exact to cents")

    @property
    def anchor(self):
        if self.page_schema == "flask-shop":
            return FLASK_ANCHORS[self.field]
        return f'[data-business-field="{self.field}"]'

    def read(self, text):
        if self.page_schema == "flask-shop" and self.field == "cart-total":
            text = TOTAL_LABEL.sub("", text.strip())
        return currency_value(text)


def verify_field(page, contract, selector):
    """The selector must resolve uniquely within the field identified by the contract."""
    if not isinstance(selector, str) or not selector.strip() or len(selector) > 320:
        return "invalid_selector"
    if any(token in selector for token in (">>", "xpath=", "internal:", "javascript:")):
        return "invalid_selector"
    try:
        anchor = page.locator(contract.anchor)
        locator = page.locator("css=" + selector)
        if anchor.count() != 1 or not anchor.is_visible():
            return "missing_or_ambiguous_field"
        if locator.count() != 1 or not locator.is_visible():
            return "missing_or_ambiguous_selection"
        field_handle = anchor.element_handle(timeout=1000)
        try:
            inside = locator.evaluate("(element, field) => field.contains(element)", field_handle, timeout=1000)
        finally:
            field_handle.dispose()
        if not inside:
            return "wrong_field"
        selected_value = contract.read(locator.inner_text(timeout=1000))
        field_value = contract.read(anchor.inner_text(timeout=1000))
        if selected_value != contract.expected or field_value != contract.expected:
            return "amount_mismatch"
        return "passed"
    except Error:
        return "browser_error"


def render_amount_page(field, total, line, *, extra="", layout="standard"):
    """Render trusted fixtures with separately addressable line and total amounts."""
    if field not in FIELD_NAMES:
        raise ValueError("invalid fixture field")
    row = f'<div class="line">商品行小计 <span id="line-amount">{escape(line)}</span></div>'
    summary = (
        f'<section class="summary"><p>合计: <strong id="total-amount" '
        f'data-business-field="{field}"><span>{escape(total)}</span></strong></p></section>'
    )
    if layout == "standard":
        return f"<main>{row}{summary}<aside>{escape(extra)}</aside></main>"
    if layout == "reordered":
        return f"<main><aside>{escape(extra)}</aside>{summary}{row}</main>"
    raise ValueError("invalid layout")
