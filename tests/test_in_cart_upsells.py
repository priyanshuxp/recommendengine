import pytest
import pandas as pd
from core.services.popular_products import PopularityService
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.in_cart_upsells import InCartUpsellService


@pytest.fixture
def upsell_setup():
    products = pd.DataFrame([
        {"product_id": "laptop_1", "tenant_id": "t1", "name": "Gaming Laptop", "category": "Computers", "subcategory": "Laptops", "price": 80000.0, "is_active": True},
        {"product_id": "mouse_1", "tenant_id": "t1", "name": "RGB Gaming Mouse", "category": "Accessories", "subcategory": "Mice", "price": 2500.0, "is_active": True},
        {"product_id": "sleeve_1", "tenant_id": "t1", "name": "Neoprene Laptop Sleeve", "category": "Accessories", "subcategory": "Cases", "price": 1200.0, "is_active": True},
        {"product_id": "stand_1", "tenant_id": "t1", "name": "Aluminium Laptop Stand", "category": "Accessories", "subcategory": "Stands", "price": 1800.0, "is_active": True},
        {"product_id": "expensive_tv", "tenant_id": "t1", "name": "65 Inch OLED TV", "category": "Television", "subcategory": "TV", "price": 150000.0, "is_active": True},
    ])

    orders = pd.DataFrame([
        {"order_id": "o1", "tenant_id": "t1", "payment_status": "paid"},
        {"order_id": "o2", "tenant_id": "t1", "payment_status": "paid"},
    ])

    order_items = pd.DataFrame([
        {"order_id": "o1", "tenant_id": "t1", "product_id": "laptop_1", "quantity": 1},
        {"order_id": "o1", "tenant_id": "t1", "product_id": "mouse_1", "quantity": 1},
        {"order_id": "o2", "tenant_id": "t1", "product_id": "laptop_1", "quantity": 1},
        {"order_id": "o2", "tenant_id": "t1", "product_id": "sleeve_1", "quantity": 1},
    ])

    fbt_service = FrequentlyBoughtTogetherService(products, orders, order_items)
    pop_service = PopularityService(products, orders, order_items)
    upsell_service = InCartUpsellService(products, orders, order_items, fbt_service, pop_service)

    return upsell_service


def test_cart_upsells_returns_items(upsell_setup):
    service = upsell_setup
    recs = service.get_cart_upsells(tenant_id="t1", cart_product_ids=["laptop_1"], limit=3)
    assert len(recs) > 0
    assert len(recs) <= 3


def test_cart_upsells_excludes_items_already_in_cart(upsell_setup):
    service = upsell_setup
    recs = service.get_cart_upsells(tenant_id="t1", cart_product_ids=["laptop_1", "mouse_1"], limit=3)
    rec_ids = [r.product_id for r in recs]
    assert "laptop_1" not in rec_ids
    assert "mouse_1" not in rec_ids


def test_cart_upsells_respects_impulse_ratio(upsell_setup):
    service = upsell_setup
    # Cart total = ₹2,500 (Mouse). Max impulse ceiling = max(2500 * 0.35, 1500) = ₹1,500
    recs = service.get_cart_upsells(tenant_id="t1", cart_product_ids=["mouse_1"], limit=3)
    rec_ids = [r.product_id for r in recs]
    # Expensive TV (₹150,000) or Laptop (₹80,000) must NEVER be recommended as an impulse add-on for a mouse!
    assert "expensive_tv" not in rec_ids
    assert "laptop_1" not in rec_ids


def test_empty_cart_falls_back_to_trending(upsell_setup):
    service = upsell_setup
    recs = service.get_cart_upsells(tenant_id="t1", cart_product_ids=[], limit=3)
    assert len(recs) > 0
