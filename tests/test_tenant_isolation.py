import pytest
import pandas as pd
from core.engine import RecommendationEngine


@pytest.fixture
def multi_tenant_engine():
    products = pd.DataFrame([
        {"product_id": "p_t1_1", "tenant_id": "tenant-1", "name": "Tenant 1 Laptop", "category": "Computers", "price": 50000.0, "is_active": True},
        {"product_id": "p_t1_2", "tenant_id": "tenant-1", "name": "Tenant 1 Mouse", "category": "Accessories", "price": 1000.0, "is_active": True},
        {"product_id": "p_t1_3", "tenant_id": "tenant-1", "name": "Tenant 1 Keyboard", "category": "Accessories", "price": 2000.0, "is_active": True},
        {"product_id": "p_t2_1", "tenant_id": "tenant-2", "name": "Tenant 2 Dress", "category": "Clothing", "price": 3000.0, "is_active": True},
        {"product_id": "p_t2_2", "tenant_id": "tenant-2", "name": "Tenant 2 Shoes", "category": "Footwear", "price": 4000.0, "is_active": True},
    ])

    orders = pd.DataFrame([
        {"order_id": "o_t1_1", "tenant_id": "tenant-1", "customer_id": "c_t1_1", "payment_status": "paid"},
        {"order_id": "o_t2_1", "tenant_id": "tenant-2", "customer_id": "c_t2_1", "payment_status": "paid"},
    ])

    order_items = pd.DataFrame([
        {"order_id": "o_t1_1", "tenant_id": "tenant-1", "product_id": "p_t1_1", "quantity": 1},
        {"order_id": "o_t1_1", "tenant_id": "tenant-1", "product_id": "p_t1_2", "quantity": 1},
        {"order_id": "o_t2_1", "tenant_id": "tenant-2", "product_id": "p_t2_1", "quantity": 1},
    ])

    tenants = pd.DataFrame([
        {"tenant_id": "tenant-1", "tenant_name": "Store One", "industry": "Electronics"},
        {"tenant_id": "tenant-2", "tenant_name": "Store Two", "industry": "Fashion"},
    ])

    customers = pd.DataFrame([
        {"customer_id": "c_t1_1", "tenant_id": "tenant-1", "name": "Customer One"},
        {"customer_id": "c_t2_1", "tenant_id": "tenant-2", "name": "Customer Two"},
    ])

    return RecommendationEngine(
        products_df=products,
        orders_df=orders,
        order_items_df=order_items,
        tenants_df=tenants,
        customers_df=customers,
    )


def test_tenant_one_popular_products_isolation(multi_tenant_engine):
    engine = multi_tenant_engine
    recs = engine.get_popular_products(tenant_id="tenant-1", limit=10)
    for r in recs:
        assert r.product_id.startswith("p_t1_")
        assert not r.product_id.startswith("p_t2_")


def test_tenant_one_similar_products_isolation(multi_tenant_engine):
    engine = multi_tenant_engine
    recs = engine.get_similar_products(tenant_id="tenant-1", product_id="p_t1_1", limit=10)
    for r in recs:
        assert r.product_id.startswith("p_t1_")
        assert not r.product_id.startswith("p_t2_")


def test_tenant_one_fbt_isolation(multi_tenant_engine):
    engine = multi_tenant_engine
    recs = engine.get_frequently_bought_together(tenant_id="tenant-1", product_id="p_t1_1", limit=10)
    for r in recs:
        assert r.product_id.startswith("p_t1_")
        assert not r.product_id.startswith("p_t2_")


def test_tenant_one_cart_upsells_isolation(multi_tenant_engine):
    engine = multi_tenant_engine
    recs = engine.get_cart_upsells(tenant_id="tenant-1", cart_product_ids=["p_t1_1"], limit=10)
    for r in recs:
        assert r.product_id.startswith("p_t1_")
        assert not r.product_id.startswith("p_t2_")


def test_tenant_one_personalized_isolation(multi_tenant_engine):
    engine = multi_tenant_engine
    recs = engine.get_personalized(tenant_id="tenant-1", customer_id="c_t1_1", limit=10)
    for r in recs:
        assert r.product_id.startswith("p_t1_")
        assert not r.product_id.startswith("p_t2_")
