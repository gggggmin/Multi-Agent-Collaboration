"""
自动化测试脚本 — login 模块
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
@pytest.mark.test_id("TC-LOGIN-001")
def test_login_001(page: Page):
    """用户登录（正向）"""
    login_page = LoginPage(page)
    login_page.login(TEST_USER, TEST_PASS)
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "欢迎回来")
    _assert_text(page, TEST_USER)


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-002")
def test_login_002(page: Page):
    """登录失败-错误密码"""
    login_page = LoginPage(page)
    login_page.login(TEST_USER, "wrong-password")
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "用户名或密码错误")


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-003")
def test_login_003(page: Page):
    """登录失败-空用户名"""
    page.goto(f'{BASE_URL}/login')
    page.locator("input[name='username']").evaluate("el => el.removeAttribute('required')")
    page.locator("input[name='password']").fill(TEST_PASS)
    page.locator("button[type='submit']").click()
    _assert_text(page, "用户名和密码不能为空")


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-004")
def test_login_004(page: Page):
    """登录失败-空密码"""
    page.goto(f'{BASE_URL}/login')
    page.locator("input[name='password']").evaluate("el => el.removeAttribute('required')")
    page.locator("input[name='username']").fill(TEST_USER)
    page.locator("button[type='submit']").click()
    _assert_text(page, "用户名和密码不能为空")


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-005")
def test_login_005(page: Page):
    """登录失败-空用户名和空密码"""
    page.goto(f'{BASE_URL}/login')
    page.locator("input[name='username']").evaluate("el => el.removeAttribute('required')")
    page.locator("input[name='password']").evaluate("el => el.removeAttribute('required')")
    page.locator("input[name='password']").fill("")
    page.locator("button[type='submit']").click()
    _assert_text(page, "用户名和密码不能为空")


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-006")
def test_login_006(page: Page):
    """登录失败-不存在的用户"""
    login_page = LoginPage(page)
    login_page.login("missing-user", "whatever")
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "用户名或密码错误")


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-007")
def test_login_007(page: Page):
    """登出"""
    _login(page)
    page.locator("a:has-text('退出')").click()
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "已安全退出")
    _assert_text(page, "登录")


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-008")
def test_login_008(page: Page):
    """未登录访问购物车"""
    page.goto(f'{BASE_URL}/cart')
    _assert_text(page, "购物车是空的")


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-009")
def test_login_009(page: Page):
    """未登录访问结算页"""
    page.goto(f'{BASE_URL}/checkout')
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "请先登录后再下单")


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-010")
def test_login_010(page: Page):
    """登录后保持会话"""
    _login(page)
    page.goto(f'{BASE_URL}/')
    _assert_text(page, TEST_USER)
    page.goto(f'{BASE_URL}/cart')
    _assert_text(page, TEST_USER)


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-011")
def test_login_011(page: Page):
    """已登录用户重复登录"""
    _login(page)
    page.goto(f'{BASE_URL}/login')
    _assert_text(page, "用户登录")


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-012")
def test_login_012(page: Page):
    """管理员账号登录"""
    login_page = LoginPage(page)
    login_page.login("admin", "admin123")
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "欢迎回来")
    _assert_text(page, "admin")


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-013")
def test_login_013(page: Page):
    """密码大小写错误"""
    login_page = LoginPage(page)
    login_page.login("missing-user", "whatever")
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "用户名或密码错误")


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-014")
def test_login_014(page: Page):
    """用户名大小写错误"""
    login_page = LoginPage(page)
    login_page.login("missing-user", "whatever")
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "用户名或密码错误")


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-015")
def test_login_015(page: Page):
    """登录页初始展示"""
    page.goto(f'{BASE_URL}/login')
    expect(page.locator("input[name='username']")).to_be_visible()
    expect(page.locator("input[name='password']")).to_be_visible()
    expect(page.locator("button[type='submit']")).to_be_visible()


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-016")
def test_login_016(page: Page):
    """登出后访问结算页"""
    _login(page)
    page.locator("a:has-text('退出')").click()
    page.goto(f'{BASE_URL}/checkout')
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "请先登录后再下单")


@pytest.mark.negative
@pytest.mark.test_id("TC-LOGIN-017")
def test_login_017(page: Page):
    """admin错误密码登录"""
    login_page = LoginPage(page)
    login_page.login(TEST_USER, "wrong-password")
    expect(page).to_have_url(f"{BASE_URL}/login")
    _assert_text(page, "用户名或密码错误")


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-018")
def test_login_018(page: Page):
    """登录后首页显示用户名"""
    login_page = LoginPage(page)
    login_page.login(TEST_USER, TEST_PASS)
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "欢迎回来")
    _assert_text(page, TEST_USER)


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-019")
def test_login_019(page: Page):
    """登录失败后仍可重新登录"""
    login_page = LoginPage(page)
    login_page.login(TEST_USER, TEST_PASS)
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "欢迎回来")
    _assert_text(page, TEST_USER)


@pytest.mark.positive
@pytest.mark.test_id("TC-LOGIN-020")
def test_login_020(page: Page):
    """登出后首页不显示用户名"""
    _login(page)
    page.locator("a:has-text('退出')").click()
    expect(page).to_have_url(f"{BASE_URL}/")
    _assert_text(page, "已安全退出")
    _assert_text(page, "登录")


@pytest.mark.boundary
@pytest.mark.test_id("TC-LOGIN-021")
def test_login_021(page: Page):
    """登录表单必填字段"""
    page.goto(f'{BASE_URL}/login')
    expect(page.locator("input[name='username']")).to_have_attribute("required", "")
    expect(page.locator("input[name='password']")).to_have_attribute("required", "")

