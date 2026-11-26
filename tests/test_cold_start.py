import pytest
import pandas as pd
from core.services.cold_start import ColdStartService
from core.services.tenant_similarity import TenantSimilarityService
from core.services.popular_products import PopularityService
from core.config import settings


@pytest.fixture
def cold_start_setup():
    tenants = pd.DataFrame([
        {"tenant_id": "t_established", "tenant_name": "Established Electronics", "industry": "Electronics", "city": "Bengaluru", "state": "Karnataka"},
        {"tenant_id": "t_new_cold", "tenant_name": "Fresh Start Electronics", "industry": "Electronics", "city": "Bengaluru", "state": "Karnataka"},
    ])

    prods_est = [
        {"product_id": f"pe_{i}", "tenant_id": "t_established", "name": f"Product {i}", "category": "Computers" if i % 2 == 0 else "Accessories", "subcategory": "Laptops", "price": 5000.0, "is_active": True}
        for i in range(25)
    ]
    prods_new = [
        {"product_id": "pn_1", "tenant_id": "t_new_cold", "name": "Ultrabook", "category": "Computers", "subcategory": "Laptops", "price": 55000.0, "is_active": True},
        {"product_id": "pn_2", "tenant_id": "t_new_cold", "name": "Wireless Mouse", "category": "Accessories", "subcategory": "Mice", "price": 900.0, "is_active": True},
    ]
    products = pd.DataFrame(prods_est + prods_new)

    # Established tenant has 1000 orders
    orders_est = [{"order_id": f"oe_{i}", "tenant_id": "t_established", "customer_id": f"ce_{i % 150}", "order_status": "COMPLETED", "payment_status": "PAID"} for i in range(1000)]
    # New tenant has 5 orders (Cold start Tier 1)
    orders_new = [{"order_id": f"on_{i}", "tenant_id": "t_new_cold", "customer_id": f"cn_{i}", "order_status": "COMPLETED", "payment_status": "PAID"} for i in range(5)]

    orders = pd.DataFrame(orders_est + orders_new)

    items_est = [
        {"order_item_id": f"ie_{i}", "tenant_id": "t_established", "order_id": f"oe_{i}", "product_id": "pe_1" if i % 2 == 0 else "pe_2", "quantity": 1, "unit_price": 5000.0}
        for i in range(1000)
    ]
    items_new = [
        {"order_item_id": f"in_{i}", "tenant_id": "t_new_cold", "order_id": f"on_{i}", "product_id": "pn_1", "quantity": 1, "unit_price": 5000.0}
        for i in range(5)
    ]
    order_items = pd.DataFrame(items_est + items_new)

    customers = pd.DataFrame([{"customer_id": f"ce_{i}", "tenant_id": "t_established"} for i in range(150)] + [{"customer_id": f"cn_{i}", "tenant_id": "t_new_cold"} for i in range(5)])

    sim_service = TenantSimilarityService(tenants, products, orders, customers)
    pop_service = PopularityService(products, orders, order_items)
    cold_service = ColdStartService(products, orders, order_items, sim_service, pop_service)

    return cold_service, products


def test_cold_start_maturity_transition(cold_start_setup):
    cold_service, _ = cold_start_setup

    tier, cross_w, own_w = cold_service.determine_data_maturity("t_new_cold")
    assert "Tier 1" in tier
    assert cross_w == settings.COLD_START_TIER_1_CROSS_WEIGHT
    assert own_w == 1.0 - settings.COLD_START_TIER_1_CROSS_WEIGHT

    tier_est, cross_est, own_est = cold_service.determine_data_maturity("t_established")
    assert "Tier 3" in tier_est or "Tier 4" in tier_est
    assert cross_est <= 0.20


def test_cold_start_recommendations_strict_tenant_isolation(cold_start_setup):
    cold_service, _ = cold_start_setup

    response = cold_service.get_cold_start_recommendations("t_new_cold", limit=5)

    assert response.tenant_id == "t_new_cold"
    assert response.is_cold_start is True
    assert "t_established" in response.contributing_tenants

    # Verify that ALL recommended products belong strictly to t_new_cold!
    # Products from t_established must NEVER be returned!
    for rec in response.recommendations:
        assert rec.product_id.startswith("pn_"), f"Violation: donor product {rec.product_id} returned to new tenant!"
        assert not rec.product_id.startswith("pe_")
