import pytest
from framework.code_gen import spree_workflows

@pytest.mark.test_id('SPREE-SEARCH-001')
def test_search_existing_product(page):
    spree_workflows.search_existing_product(page)

@pytest.mark.test_id('SPREE-SEARCH-002')
def test_search_missing_product(page):
    spree_workflows.search_missing_product(page)
