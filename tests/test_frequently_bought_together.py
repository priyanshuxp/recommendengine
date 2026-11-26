import pytest
import pandas as pd
from core.services.fbt import FrequentlyBoughtTogetherService


@pytest.fixture
def sample_fbt_data():
    products = pd.DataFrame([
        {"product_id": "p_laptop", "tenant_id": "tenant-1", "name": "Laptop", "category": "Computers", "price": 50000.0, "is_active": True},
        {"product_id": "p_mouse", "tenant_id": "tenant-1", "name": "Wireless Mouse", "category": "Accessories", "price": 1000.0, "is_active": True},
        {"product_id": "p_bag", "tenant_id": "tenant-1", "name": "Laptop Backpack", "category": "Bags", "price": 2000.0, "is_active": True},
        {"product_id": "p_shirt", "tenant_id": "tenant-1", "name": "Cotton Shirt", "category": "Clothing", "price": 800.0, "is_active": True},
        {"product_id": "p_tenant2_mouse", "tenant_id": "tenant-2", "name": "Mouse", "category": "Accessories", "price": 1200.0, "is_active": True},
    ])

    orders = pd.DataFrame([
        {"order_id": "o1", "tenant_id": "tenant-1", "payment_status": "PAID", "order_status": "COMPLETED"},
        {"order_id": "o2", "tenant_id": "tenant-1", "payment_status": "PAID", "order_status": "COMPLETED"},
        {"order_id": "o3", "tenant_id": "tenant-1", "payment_status": "PAID", "order_status": "COMPLETED"},
        {"order_id": "o4", "tenant_id": "tenant-2", "payment_status": "PAID", "order_status": "COMPLETED"},
    ])

    order_items = pd.DataFrame([
        # Order 1: Laptop + Mouse + Bag
        {"order_item_id": "oi1", "tenant_id": "tenant-1", "order_id": "o1", "product_id": "p_laptop", "quantity": 1},
        {"order_item_id": "oi2", "tenant_id": "tenant-1", "order_id": "o1", "product_id": "p_mouse", "quantity": 1},
        {"order_item_id": "oi3", "tenant_id": "tenant-1", "order_id": "o1", "product_id": "p_bag", "quantity": 1},
        # Order 2: Laptop + Mouse
        {"order_item_id": "oi4", "tenant_id": "tenant-1", "order_id": "o2", "product_id": "p_laptop", "quantity": 1},
        {"order_item_id": "oi5", "tenant_id": "tenant-1", "order_id": "o2", "product_id": "p_mouse", "quantity": 1},
        # Order 3: Shirt only
        {"order_item_id": "oi6", "tenant_id": "tenant-1", "order_id": "o3", "product_id": "p_shirt", "quantity": 1},
        # Order 4: Tenant 2 order
        {"order_item_id": "oi7", "tenant_id": "tenant-2", "order_id": "o4", "product_id": "p_tenant2_mouse", "quantity": 1},
    ])

    return products, orders, order_items


def test_fbt_associations(sample_fbt_data):
    prods, orders, items = sample_fbt_data
    service = FrequentlyBoughtTogetherService(prods, orders, items)

    recs = service.get_frequently_bought_together(tenant_id="tenant-1", product_id="p_laptop", limit=5)

    rec_ids = [r.product_id for r in recs]
    # Laptop is bought with mouse (2 times) and bag (1 time)
    assert "p_mouse" in rec_ids
    assert "p_laptop" not in rec_ids, "Input product should never be recommended to itself"
    assert "p_tenant2_mouse" not in rec_ids, "Tenant isolation violation"

    # Mouse has higher co-occurrence than bag
    mouse_rec = next(r for r in recs if r.product_id == "p_mouse")
    assert "Lift" in mouse_rec.reason or "Bought together" in mouse_rec.reason


def test_fbt_insufficient_transactions(sample_fbt_data):
    prods, orders, items = sample_fbt_data
    service = FrequentlyBoughtTogetherService(prods, orders, items)

    # Shirt was only bought alone in order 3
    recs = service.get_frequently_bought_together(tenant_id="tenant-1", product_id="p_shirt", limit=5)
    assert recs == []


def test_fbt_tenant_isolation(sample_fbt_data):
    prods, orders, items = sample_fbt_data
    service = FrequentlyBoughtTogetherService(prods, orders, items)

    recs = service.get_frequently_bought_together(tenant_id="tenant-2", product_id="p_tenant2_mouse", limit=5)
    # Tenant 2 has no multi-product orders
    assert recs == []
