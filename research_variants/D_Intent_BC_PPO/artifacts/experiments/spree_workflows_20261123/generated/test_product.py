import pytest
from framework.code_gen import spree_workflows

@pytest.mark.test_id('SPREE-PRODUCT-001')
def test_open_home(page):
    spree_workflows.open_home(page)

@pytest.mark.test_id('SPREE-PRODUCT-002')
def test_browse_catalog(page):
    spree_workflows.browse_catalog(page)

@pytest.mark.test_id('SPREE-PRODUCT-003')
def test_open_product_detail(page):
    spree_workflows.open_product_detail(page)
