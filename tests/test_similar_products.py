import pytest
import pandas as pd
from core.services.similar_products import SimilarProductsService


@pytest.fixture
def sample_products():
    return pd.DataFrame([
        {
            "product_id": "p1",
            "tenant_id": "tenant-A",
            "name": "Men Blue Denim Jeans",
            "category": "Jeans",
            "subcategory": "Men Denim",
            "brand": "Levis",
            "description": "Classic blue denim straight fit jeans",
            "gender": "Men",
            "color": "Blue",
            "material": "Denim",
            "price": 2000.0,
            "is_active": True,
        },
        {
            "product_id": "p2",
            "tenant_id": "tenant-A",
            "name": "Men Dark Blue Denim Jeans",
            "category": "Jeans",
            "subcategory": "Men Denim",
            "brand": "Levis",
            "description": "Dark blue denim slim fit jeans",
            "gender": "Men",
            "color": "Blue",
            "material": "Denim",
            "price": 2200.0,
            "is_active": True,
        },
        {
            "product_id": "p3",
            "tenant_id": "tenant-A",
            "name": "Women Silk Dress",
            "category": "Dresses",
            "subcategory": "Party Wear",
            "brand": "Zara",
            "description": "Red silk party dress for women",
            "gender": "Women",
            "color": "Red",
            "material": "Silk",
            "price": 4500.0,
            "is_active": True,
        },
        {
            "product_id": "p4",
            "tenant_id": "tenant-B",
            "name": "Men Blue Denim Jeans Tenant B",
            "category": "Jeans",
            "subcategory": "Men Denim",
            "brand": "Levis",
            "description": "Classic blue denim straight fit jeans",
            "gender": "Men",
            "color": "Blue",
            "material": "Denim",
            "price": 2000.0,
            "is_active": True,
        },
        {
            "product_id": "p5",
            "tenant_id": "tenant-A",
            "name": "Inactive Jeans",
            "category": "Jeans",
            "subcategory": "Men Denim",
            "brand": "Levis",
            "description": "Inactive denim jeans",
            "gender": "Men",
            "color": "Blue",
            "material": "Denim",
            "price": 1900.0,
            "is_active": False,
        },
    ])


def test_similar_products_tenant_isolation(sample_products):
    service = SimilarProductsService(sample_products)
    recs = service.get_similar_products(tenant_id="tenant-A", product_id="p1", limit=10)

    # All recommended products must belong strictly to tenant-A
    for rec in recs:
        assert rec.product_id != "p4", "Cross-tenant product p4 was recommended to tenant-A!"
        assert rec.product_id != "p1", "Target product cannot recommend itself!"
        assert rec.product_id != "p5", "Inactive product should not be recommended!"


def test_similar_products_similarity_ranking(sample_products):
    service = SimilarProductsService(sample_products)
    recs = service.get_similar_products(tenant_id="tenant-A", product_id="p1", limit=5)

    assert len(recs) >= 1
    # p2 should be the most similar to p1 (both are Men Blue Denim Jeans by Levis)
    top_rec = recs[0]
    assert top_rec.product_id == "p2"
    assert top_rec.score > 0.5
    assert "Jeans" in top_rec.category or "Levis" in top_rec.reason


def test_similar_products_empty_data():
    empty_df = pd.DataFrame(columns=["product_id", "tenant_id", "category", "price", "is_active"])
    service = SimilarProductsService(empty_df)
    recs = service.get_similar_products(tenant_id="tenant-A", product_id="p1")
    assert recs == []


def test_similar_products_single_product_in_tenant(sample_products):
    single_tenant_df = pd.DataFrame([
        {"product_id": "lonely_prod", "tenant_id": "tenant-C", "category": "Books", "price": 100.0, "is_active": True}
    ])
    service = SimilarProductsService(single_tenant_df)
    recs = service.get_similar_products(tenant_id="tenant-C", product_id="lonely_prod")
    assert recs == []
