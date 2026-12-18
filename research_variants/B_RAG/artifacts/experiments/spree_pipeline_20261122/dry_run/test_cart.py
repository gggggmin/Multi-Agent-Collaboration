import pytest
from framework.code_gen import spree_workflows

@pytest.mark.test_id('SPREE-CART-001')
def test_add_product_to_cart(page):
    spree_workflows.add_product_to_cart(page)

@pytest.mark.test_id('SPREE-CART-006')
def test_show_empty_cart(page):
    spree_workflows.show_empty_cart(page)

@pytest.mark.test_id('SPREE-CART-008')
def test_preserve_cart_on_refresh(page):
    spree_workflows.preserve_cart_on_refresh(page)
