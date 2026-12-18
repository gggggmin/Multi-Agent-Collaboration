from framework.code_gen.spree_workflows import SpreeTestAgent


def test_spree_codegen_maps_supported_reference_and_records_unbound_case(tmp_path):
    cases = [
        {
            "test_id": "SPREE-SEARCH-001",
            "module": "search",
            "requirement_refs": ["功能1：关键词搜索商品"],
        },
        {
            "test_id": "SPREE-SEARCH-005",
            "module": "search",
            "requirement": "价格区间筛选",
        },
    ]
    agent = SpreeTestAgent()

    assert agent.generate(cases, [], str(tmp_path)) == [str(tmp_path / "test_search.py")]
    assert agent.status["mapped"][0]["pytest_node"] == "test_search.py::test_search_existing_product"
    assert agent.status["not_executed"][0]["test_id"] == "SPREE-SEARCH-005"
    assert "/test/reset" not in (tmp_path / "conftest.py").read_text(encoding="utf-8")
