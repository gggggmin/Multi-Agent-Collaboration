"""Page Object — CartPage"""
from framework.code_gen.templates.pom_base import BasePage

class CartPage(BasePage):
    """CartPage 页面对象"""

    # 元素定位器
    CHECKOUT_LINK = "a:has-text('去结算')"
    DELETE_BUTTONS = "button:has-text('删除')"
    INCREASE_BUTTONS = "button:has-text('+')"
    DECREASE_BUTTONS = "button:has-text('−')"
    EMPTY_CART_TEXT = "text=购物车是空的"

    def go_to_cart(self, ):
        self.navigate("/cart")

    def checkout(self, ):
        self.page.click(self.CHECKOUT_LINK)
        self.page.wait_for_load_state("networkidle")
