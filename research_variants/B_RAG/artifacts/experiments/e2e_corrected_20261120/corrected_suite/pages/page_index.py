"""Page Object — IndexPage"""
from framework.code_gen.templates.pom_base import BasePage

class IndexPage(BasePage):
    """IndexPage 页面对象"""

    # 元素定位器
    SEARCH_INPUT = "input[name='keyword']"
    SEARCH_BUTTON = "button[type='submit']"
    CATEGORY_SELECT = "select[name='category']"
    CART_BUTTONS = "form button:has-text('加入购物车')"
    PRODUCT_CARDS = ".card"
    LOGOUT_LINK = "a:has-text('退出')"

    def search(self, keyword: str = ""):
        self.navigate("/")
        self.page.fill(self.SEARCH_INPUT, keyword)
        self.page.click(self.SEARCH_BUTTON)
        self.page.wait_for_load_state("networkidle")

    def filter_category(self, category: str):
        self.navigate("/")
        self.page.select_option(self.CATEGORY_SELECT, category)
        self.page.click(self.SEARCH_BUTTON)
        self.page.wait_for_load_state("networkidle")

    def add_to_cart(self, product_id: str):
        self.navigate("/")
        self.page.click(f"form:has(input[name='product_id'][value='{product_id}']) button[type='submit']")
        self.page.wait_for_load_state("networkidle")
