"""
自动化测试脚本 — cart 模块
"""
import sys, os
# 将 output/ 与项目根目录加入 path，使 pages/ 和 framework/ 均可导入
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

import pytest
from playwright.sync_api import Page, expect

# Page Object 导入
from pages.page_login import LoginPage
from pages.page_index import IndexPage
from pages.page_cart import CartPage

BASE_URL = "http://localhost:5000"

TEST_USER = "testuser"
TEST_PASS = "password123"


def _assert_text(page: Page, text: str):
    expect(page.locator("body")).to_contain_text(text)


def _login(page: Page):
    login_page = LoginPage(page)
    login_page.login(TEST_USER, TEST_PASS)
    _assert_text(page, "欢迎回来")


def _add_product(page: Page, product_id: str = "p001"):
    index_page = IndexPage(page)
    index_page.add_to_cart(product_id)
    _assert_text(page, "加入购物车")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-001")
def test_cart_001(page: Page):
    """添加商品到购物车（正向）"""
    _add_product(page, "p001")
    expect(page).to_have_url(f"{BASE_URL}/cart")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "合计")


@pytest.mark.negative
@pytest.mark.test_id("TC-CART-002")
def test_cart_002(page: Page):
    """添加无货商品到购物车"""
    page.goto(f'{BASE_URL}/')
    out_of_stock = page.locator("form:has(input[name='product_id'][value='p003']) button")
    expect(out_of_stock).to_be_disabled()
    expect(out_of_stock).to_contain_text("暂时缺货")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CART-003")
def test_cart_003(page: Page):
    """添加商品超过库存"""
    page.goto(f'{BASE_URL}/')
    for _ in range(6):
        page.locator("form:has(input[name='product_id'][value='p002']) button").click()
        page.wait_for_load_state("networkidle")
        if "库存不足" in page.locator("body").inner_text():
            break
        page.goto(f"{BASE_URL}/")
    _assert_text(page, "库存不足")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-004")
def test_cart_004(page: Page):
    """查看购物车"""
    _add_product(page, "p001")
    _assert_text(page, "华为MateBook X Pro")
    _add_product(page, "p001")
    card = page.locator(".card").filter(has_text="华为MateBook X Pro")
    expect(card.get_by_text("2", exact=True)).to_be_visible()
    expect(card.get_by_text("¥8999.00", exact=True)).to_be_visible()
    expect(card.get_by_text("¥17998.00", exact=True)).to_be_visible()


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-005")
def test_cart_005(page: Page):
    """增加购物车商品数量"""
    _add_product(page, "p001")
    page.locator("button:has-text('+')").click()
    expect(page.locator("text=2")).to_be_visible()


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-006")
def test_cart_006(page: Page):
    """减少购物车商品数量"""
    _add_product(page, "p001")
    page.locator("button:has-text('+')").click()
    page.locator("button:has-text('−')").click()
    expect(page.locator("text=1")).to_be_visible()


@pytest.mark.boundary
@pytest.mark.test_id("TC-CART-007")
def test_cart_007(page: Page):
    """减少商品数量至0（删除）"""
    _add_product(page, "p001")
    page.locator("button:has-text('−')").click()
    _assert_text(page, "购物车是空的")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-008")
def test_cart_008(page: Page):
    """删除购物车商品"""
    _add_product(page, "p001")
    page.locator("button:has-text('删除')").click()
    _assert_text(page, "已从购物车移除")
    _assert_text(page, "购物车是空的")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CART-009")
def test_cart_009(page: Page):
    """空购物车页面"""
    cart_page = CartPage(page)
    cart_page.go_to_cart()
    _assert_text(page, "购物车是空的")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-010")
def test_cart_010(page: Page):
    """添加多种商品到购物车"""
    _add_product(page, "p001")
    page.goto(f'{BASE_URL}/')
    _add_product(page, "p004")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "iPhone 16 Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-011")
def test_cart_011(page: Page):
    """连续增加商品数量到3"""
    _add_product(page, "p001")
    page.locator("button:has-text('+')").click()
    page.locator("button:has-text('+')").click()
    expect(page.locator("text=3")).to_be_visible()


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-012")
def test_cart_012(page: Page):
    """减少数量后仍保留商品"""
    _add_product(page, "p001")
    page.locator("button:has-text('+')").click()
    page.locator("button:has-text('−')").click()
    expect(page.locator("text=1")).to_be_visible()
    _assert_text(page, "华为MateBook X Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-013")
def test_cart_013(page: Page):
    """多商品购物车删除单个商品"""
    _add_product(page, "p001")
    page.goto(f'{BASE_URL}/')
    _add_product(page, "p004")
    page.locator("form:has(input[name='product_id'][value='p001']) button:has-text('删除')").click()
    expect(page.locator("body")).not_to_contain_text("华为MateBook X Pro")
    _assert_text(page, "iPhone 16 Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-014")
def test_cart_014(page: Page):
    """购物车合计金额展示"""
    _add_product(page, "p001")
    _assert_text(page, "合计")
    _assert_text(page, "¥8999.00")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-015")
def test_cart_015(page: Page):
    """购物车商品单价展示"""
    _add_product(page, "p001")
    _assert_text(page, "¥8999.00")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-016")
def test_cart_016(page: Page):
    """购物车数量展示"""
    _add_product(page, "p001")
    expect(page.locator("text=1")).to_be_visible()


@pytest.mark.boundary
@pytest.mark.test_id("TC-CART-017")
def test_cart_017(page: Page):
    """空购物车去逛逛入口"""
    cart_page = CartPage(page)
    cart_page.go_to_cart()
    _assert_text(page, "购物车是空的")
    _assert_text(page, "去逛逛")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-018")
def test_cart_018(page: Page):
    """添加手机商品到购物车"""
    _add_product(page, "p004")
    _assert_text(page, "iPhone 16 Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CART-019")
def test_cart_019(page: Page):
    """添加耳机商品到购物车"""
    _add_product(page, "p007")
    _assert_text(page, "Sony WH-1000XM6")

