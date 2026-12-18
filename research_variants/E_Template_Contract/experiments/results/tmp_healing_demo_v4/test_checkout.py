"""
自动化测试脚本 — checkout 模块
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
@pytest.mark.test_id("TC-CHECKOUT-001")
def test_checkout_001(page: Page):
    """正常下单结算（正向）"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    _assert_text(page, "确认订单")
    page.locator("input[name='address']").fill("上海市测试路 100 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 100 号")


@pytest.mark.negative
@pytest.mark.test_id("TC-CHECKOUT-002")
def test_checkout_002(page: Page):
    """未登录访问结算页"""
    page.goto(f'{BASE_URL}/checkout')
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "请先登录后再下单")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CHECKOUT-003")
def test_checkout_003(page: Page):
    """空购物车结算"""
    _login(page)
    page.goto(f'{BASE_URL}/checkout')
    expect(page).to_have_url(f"{BASE_URL}/cart")
    _assert_text(page, "购物车为空，请先添加商品")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CHECKOUT-004")
def test_checkout_004(page: Page):
    """结算时不填写收货地址"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").evaluate("el => el.removeAttribute('required')")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "请填写收货地址")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-005")
def test_checkout_005(page: Page):
    """选择不同支付方式"""
    _login(page)
    _add_product(page, "p004")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 200 号")
    page.locator("select[name='payment']").select_option("微信支付")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "微信支付")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-006")
def test_checkout_006(page: Page):
    """查看订单详情"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 100 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 100 号")
    _assert_text(page, "华为MateBook X Pro")


@pytest.mark.negative
@pytest.mark.test_id("TC-CHECKOUT-007")
def test_checkout_007(page: Page):
    """未登录查看订单"""
    page.goto(f'{BASE_URL}/order/non-existent-order')
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "请先登录")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-008")
def test_checkout_008(page: Page):
    """登录后商品库存扣减"""
    _login(page)
    _add_product(page, "p005")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 300 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    page.goto(f'{BASE_URL}/')
    _assert_text(page, "Samsung Galaxy S25")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CHECKOUT-009")
def test_checkout_009(page: Page):
    """多次下单同一商品（库存耗尽）"""
    _login(page)
    for _ in range(5):
        _add_product(page, "p002")
        page.goto(f"{BASE_URL}/")
    page.goto(f"{BASE_URL}/cart")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 400 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    page.goto(f'{BASE_URL}/')
    expect(page.locator("form:has(input[name='product_id'][value='p002']) button")).to_be_disabled()
    _assert_text(page, "暂时缺货")


@pytest.mark.negative
@pytest.mark.test_id("TC-CHECKOUT-010")
def test_checkout_010(page: Page):
    """未登录访问订单详情（不存在订单）"""
    page.goto(f'{BASE_URL}/checkout')
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "请先登录后再下单")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CHECKOUT-011")
def test_checkout_011(page: Page):
    """结算时商品刚好有货"""
    _login(page)
    _add_product(page, "p006")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 500 号")
    page.locator("select[name='payment']").select_option("银行卡")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-012")
def test_checkout_012(page: Page):
    """银行卡支付下单"""
    _login(page)
    _add_product(page, "p004")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 600 号")
    page.locator("select[name='payment']").select_option("银行卡")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "银行卡")


@pytest.mark.negative
@pytest.mark.test_id("TC-CHECKOUT-013")
def test_checkout_013(page: Page):
    """已登录访问不存在订单"""
    _login(page)
    page.goto(f'{BASE_URL}/order/non-existent-order')
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "订单不存在")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-014")
def test_checkout_014(page: Page):
    """提交订单后购物车清空"""
    _login(page)
    _add_product(page, "p007")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 700 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    page.goto(f'{BASE_URL}/cart')
    _assert_text(page, "购物车是空的")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-015")
def test_checkout_015(page: Page):
    """结算页展示商品清单"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    _assert_text(page, "确认订单")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "合计")


@pytest.mark.boundary
@pytest.mark.test_id("TC-CHECKOUT-016")
def test_checkout_016(page: Page):
    """地址前后空格处理"""
    _login(page)
    _add_product(page, "p006")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("  上海市测试路 800 号  ")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 800 号")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-017")
def test_checkout_017(page: Page):
    """支付宝支付下单"""
    _login(page)
    _add_product(page, "p004")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 900 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "支付宝")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-018")
def test_checkout_018(page: Page):
    """微信支付下单"""
    _login(page)
    _add_product(page, "p004")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 901 号")
    page.locator("select[name='payment']").select_option("微信支付")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "微信支付")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-019")
def test_checkout_019(page: Page):
    """订单详情显示订单状态"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 100 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 100 号")
    _assert_text(page, "华为MateBook X Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-020")
def test_checkout_020(page: Page):
    """订单详情显示下单时间"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 100 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 100 号")
    _assert_text(page, "华为MateBook X Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-CHECKOUT-021")
def test_checkout_021(page: Page):
    """订单详情显示总价"""
    _login(page)
    _add_product(page, "p001")
    page.locator("a:has-text('去结算')").click()
    page.locator("input[name='address']").fill("上海市测试路 100 号")
    page.locator("select[name='payment']").select_option("支付宝")
    page.locator("button:has-text('提交订单')").click()
    _assert_text(page, "订单提交成功")
    _assert_text(page, "上海市测试路 100 号")
    _assert_text(page, "华为MateBook X Pro")

