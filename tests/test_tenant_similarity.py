import pytest
import pandas as pd
from core.services.tenant_similarity import TenantSimilarityService
from core.config import settings


@pytest.fixture
def sample_tenant_data():
    tenants = pd.DataFrame([
        {
            "tenant_id": "tenant-elec-big",
            "tenant_name": "Mega Electronics",
            "industry": "Electronics",
            "state": "Karnataka",
            "city": "Bengaluru",
        },
        {
            "tenant_id": "tenant-elec-new",
            "tenant_name": "New Electro Store",
            "industry": "Electronics",
            "state": "Karnataka",
            "city": "Bengaluru",
        },
        {
            "tenant_id": "tenant-fashion",
            "tenant_name": "Fashion Hub",
            "industry": "Fashion",
            "state": "Maharashtra",
            "city": "Mumbai",
        },
    ])

    # Big tenant: 200 customers, 1000 orders, 100 products (eligible)
    prods_big = [{"product_id": f"p_b_{i}", "tenant_id": "tenant-elec-big", "category": "Laptops", "subcategory": "Gaming", "brand": "Dell", "price": 50000.0, "is_active": True} for i in range(100)]
    # New tenant: 5 customers, 10 orders, 10 products (not eligible contributor)
    prods_new = [{"product_id": f"p_n_{i}", "tenant_id": "tenant-elec-new", "category": "Laptops", "subcategory": "Ultrabooks", "brand": "Dell", "price": 48000.0, "is_active": True} for i in range(10)]
    # Fashion tenant: 200 customers, 1000 orders, 100 products (eligible, but different industry)
    prods_fash = [{"product_id": f"p_f_{i}", "tenant_id": "tenant-fashion", "category": "Dresses", "subcategory": "Evening", "brand": "Zara", "price": 3000.0, "is_active": True} for i in range(100)]

    products = pd.DataFrame(prods_big + prods_new + prods_fash)

    orders = pd.DataFrame(
        [{"order_id": f"ob_{i}", "tenant_id": "tenant-elec-big"} for i in range(1000)] +
        [{"order_id": f"on_{i}", "tenant_id": "tenant-elec-new"} for i in range(10)] +
        [{"order_id": f"of_{i}", "tenant_id": "tenant-fashion"} for i in range(1000)]
    )

    customers = pd.DataFrame(
        [{"customer_id": f"cb_{i}", "tenant_id": "tenant-elec-big"} for i in range(200)] +
        [{"customer_id": f"cn_{i}", "tenant_id": "tenant-elec-new"} for i in range(5)] +
        [{"customer_id": f"cf_{i}", "tenant_id": "tenant-fashion"} for i in range(200)]
    )

    return tenants, products, orders, customers


def test_contributor_eligibility_thresholds(sample_tenant_data):
    tenants, prods, orders, custs = sample_tenant_data
    service = TenantSimilarityService(tenants, prods, orders, custs)

    # Mega Electronics has 200 customers, 1000 orders, 100 products -> Eligible
    assert service.is_eligible_contributor("tenant-elec-big") is True

    # New Electro Store has 5 customers, 10 orders -> Not eligible
    assert service.is_eligible_contributor("tenant-elec-new") is False

    # Fashion Hub has sufficient volume -> Eligible
    assert service.is_eligible_contributor("tenant-fashion") is True


def test_tenant_similarity_calculation(sample_tenant_data):
    tenants, prods, orders, custs = sample_tenant_data
    service = TenantSimilarityService(tenants, prods, orders, custs)

    # Similarity between two electronics stores should be high
    sim_elec = service.compute_similarity("tenant-elec-new", "tenant-elec-big")
    # Similarity between electronics and fashion store should be low
    sim_cross = service.compute_similarity("tenant-elec-new", "tenant-fashion")

    assert sim_elec > sim_cross
    assert sim_elec >= settings.TENANT_SIMILARITY_THRESHOLD


def test_find_eligible_similar_tenants(sample_tenant_data):
    tenants, prods, orders, custs = sample_tenant_data
    service = TenantSimilarityService(tenants, prods, orders, custs)

    # Target: New Electronics store looking for established donors
    eligible_donors = service.find_eligible_similar_tenants("tenant-elec-new")

    donor_ids = [d[0] for d in eligible_donors]
    assert "tenant-elec-big" in donor_ids
    # New tenant itself cannot be a donor
    assert "tenant-elec-new" not in donor_ids
