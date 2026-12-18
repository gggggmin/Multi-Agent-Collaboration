"""Page Object — LoginPage"""
from framework.code_gen.templates.pom_base import BasePage

class LoginPage(BasePage):
    """LoginPage 页面对象"""

    # 元素定位器
    USERNAME_INPUT = "input[name='username']"
    PASSWORD_INPUT = "input[name='password']"
    LOGIN_BUTTON = "button[type='submit']"
    ERROR_FLASH = ".flash.error"
    SUCCESS_FLASH = ".flash.success"

    def login(self, username: str, password: str):
        self.navigate("/login")
        self.page.fill(self.USERNAME_INPUT, username)
        self.page.fill(self.PASSWORD_INPUT, password)
        self.page.click(self.LOGIN_BUTTON)
        self.page.wait_for_load_state("networkidle")

    def get_error_message(self, ):
        return self.get_text(self.ERROR_FLASH)

    def get_success_message(self, ):
        return self.get_text(self.SUCCESS_FLASH)
