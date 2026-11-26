import pytest
import pandas as pd
from core.services.popular_products import PopularityService


@pytest.fixture
def popularity_setup():
    products = pd.DataFrame([
        {"product_id": "p1", "tenant_id": "t1", "name": "Laptop Pro", "category": "Laptops", "price": 60000.0, "is_active": True},
        {"product_id": "p2", "tenant_id": "t1", "name": "Laptop Air", "category": "Laptops", "price": 45000.0, "is_active": True},
        {"product_id": "p3", "tenant_id": "t1", "name": "Wireless Mouse", "category": "Accessories", "price": 1000.0, "is_active": True},
        {"product_id": "p4", "tenant_id": "t1", "name": "Old Cable", "category": "Accessories", "price": 300.0, "is_active": False},
        {"product_id": "p5", "tenant_id": "t2", "name": "Competitor Phone", "category": "Phones", "price": 20000.0, "is_active": True},
    ])

    orders = pd.DataFrame([
        {"order_id": "o1", "tenant_id": "t1", "customer_id": "c1"},
        {"order_id": "o2", "tenant_id": "t1", "customer_id": "c2"},
        {"order_id": "o3", "tenant_id": "t1", "customer_id": "c3"},
    ])

    order_items = pd.DataFrame([
        {"order_id": "o1", "tenant_id": "t1", "product_id": "p1", "quantity": 1},
        {"order_id": "o2", "tenant_id": "t1", "product_id": "p1", "quantity": 2},
        {"order_id": "o3", "tenant_id": "t1", "product_id": "p3", "quantity": 5},
    ])

    return PopularityService(products, orders, order_items)


def test_popularity_returns_recommendations(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", limit=5)
    assert len(recs) > 0
    assert len(recs) <= 5


def test_recommendation_limit_is_respected(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", limit=2)
    assert len(recs) <= 2


def test_zero_limit_returns_empty_list(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", limit=0)
    assert recs == []


def test_recommendations_belong_to_same_tenant(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", limit=10)
    for r in recs:
        assert r.product_id != "p5"  # p5 belongs to t2


def test_recommendations_are_active_products(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", limit=10)
    rec_ids = [r.product_id for r in recs]
    assert "p4" not in rec_ids  # p4 is inactive


def test_category_level_popularity_filter(popularity_setup):
    service = popularity_setup
    recs = service.get_tenant_popular_products(tenant_id="t1", category="Accessories", limit=5)
    assert len(recs) > 0
    for r in recs:
        assert r.category == "Accessories"
