"""
自动化测试脚本 — search 模块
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
@pytest.mark.test_id("TC-SEARCH-001")
def test_search_001(page: Page):
    """按关键词搜索（正向）"""
    index_page = IndexPage(page)
    index_page.search("华为")
    _assert_text(page, "华为MateBook X Pro")
    expect(page.locator("body")).not_to_contain_text("Apple MacBook Air M3")


@pytest.mark.negative
@pytest.mark.test_id("TC-SEARCH-002")
def test_search_002(page: Page):
    """按关键词搜索-无结果"""
    index_page = IndexPage(page)
    index_page.search("不存在的商品xyz")
    _assert_text(page, "没有找到匹配的商品")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-003")
def test_search_003(page: Page):
    """按分类筛选-手机"""
    index_page = IndexPage(page)
    index_page.filter_category("手机")
    _assert_text(page, "iPhone 16 Pro")
    _assert_text(page, "小米14 Ultra")
    expect(page.locator("body")).not_to_contain_text("华为MateBook X Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-004")
def test_search_004(page: Page):
    """按分类筛选-笔记本"""
    index_page = IndexPage(page)
    index_page.filter_category("笔记本")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "Apple MacBook Air M3")
    expect(page.locator("body")).not_to_contain_text("iPhone 16 Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-005")
def test_search_005(page: Page):
    """关键词+分类组合搜索"""
    page.goto(f'{BASE_URL}/')
    page.locator("input[name='keyword']").fill("Apple")
    page.locator("select[name='category']").select_option("笔记本")
    page.get_by_role("button", name="搜索").click()
    _assert_text(page, "Apple MacBook Air M3")
    expect(page.locator("body")).not_to_contain_text("iPhone 16 Pro")


@pytest.mark.boundary
@pytest.mark.test_id("TC-SEARCH-006")
def test_search_006(page: Page):
    """空关键词搜索"""
    index_page = IndexPage(page)
    index_page.search("")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "iPhone 16 Pro")
    expect(page.locator(".card")).to_have_count(8)


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-007")
def test_search_007(page: Page):
    """搜索无货商品"""
    index_page = IndexPage(page)
    index_page.search("ThinkPad")
    _assert_text(page, "ThinkPad X1 Carbon")
    _assert_text(page, "无货")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-008")
def test_search_008(page: Page):
    """分类筛选-耳机（含无货商品）"""
    index_page = IndexPage(page)
    index_page.filter_category("耳机")
    _assert_text(page, "Sony WH-1000XM6")
    _assert_text(page, "AirPods Pro 3")
    _assert_text(page, "无货")


@pytest.mark.boundary
@pytest.mark.test_id("TC-SEARCH-009")
def test_search_009(page: Page):
    """搜索空字符串"""
    index_page = IndexPage(page)
    index_page.search("")
    _assert_text(page, "华为MateBook X Pro")
    _assert_text(page, "iPhone 16 Pro")
    expect(page.locator(".card")).to_have_count(8)


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-010")
def test_search_010(page: Page):
    """搜索Apple关键词"""
    index_page = IndexPage(page)
    index_page.search("Apple")
    _assert_text(page, "Apple MacBook Air M3")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-011")
def test_search_011(page: Page):
    """搜索小米关键词"""
    index_page = IndexPage(page)
    index_page.search("小米")
    _assert_text(page, "小米14 Ultra")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-012")
def test_search_012(page: Page):
    """搜索Samsung关键词"""
    index_page = IndexPage(page)
    index_page.search("Samsung")
    _assert_text(page, "Samsung Galaxy S25")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-013")
def test_search_013(page: Page):
    """关键词大小写不敏感搜索"""
    index_page = IndexPage(page)
    index_page.search("iphone")
    _assert_text(page, "iPhone 16 Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-014")
def test_search_014(page: Page):
    """手机分类排除笔记本"""
    index_page = IndexPage(page)
    index_page.filter_category("手机")
    _assert_text(page, "iPhone 16 Pro")
    _assert_text(page, "小米14 Ultra")
    expect(page.locator("body")).not_to_contain_text("华为MateBook X Pro")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-015")
def test_search_015(page: Page):
    """搜索Sony关键词"""
    index_page = IndexPage(page)
    index_page.search("Sony")
    _assert_text(page, "Sony WH-1000XM6")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-016")
def test_search_016(page: Page):
    """搜索AirPods关键词"""
    index_page = IndexPage(page)
    index_page.search("AirPods")
    _assert_text(page, "AirPods Pro 3")
    _assert_text(page, "无货")


@pytest.mark.negative
@pytest.mark.test_id("TC-SEARCH-017")
def test_search_017(page: Page):
    """关键词与分类不匹配"""
    page.goto(f'{BASE_URL}/')
    page.locator("input[name='keyword']").fill("Apple")
    page.locator("select[name='category']").select_option("手机")
    page.get_by_role("button", name="搜索").click()
    _assert_text(page, "没有找到匹配的商品")


@pytest.mark.positive
@pytest.mark.test_id("TC-SEARCH-018")
def test_search_018(page: Page):
    """搜索结果保留关键词"""
    index_page = IndexPage(page)
    index_page.search("华为")
    expect(page.locator("input[name='keyword']")).to_have_value("华为")


@pytest.mark.boundary
@pytest.mark.test_id("TC-SEARCH-019")
def test_search_019(page: Page):
    """全部分类显示所有商品"""
    index_page = IndexPage(page)
    index_page.filter_category("全部")
    expect(page.locator(".card")).to_have_count(8)

