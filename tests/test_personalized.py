import pytest
import pandas as pd
from core.services.similar_products import SimilarProductsService
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.popular_products import PopularityService
from core.pipeline.candidate_generation import CandidateGenerator
from core.pipeline.scoring import CandidateScorer
from core.pipeline.ranking import RecommendationRanker
from core.services.personalized import PersonalizedRecommendationService


@pytest.fixture
def personalized_setup():
    products = pd.DataFrame([
        {"product_id": "p_shoes", "tenant_id": "tenant-sports", "name": "Running Shoes", "category": "Footwear", "brand": "Nike", "price": 4000.0, "is_active": True},
        {"product_id": "p_socks", "tenant_id": "tenant-sports", "name": "Sports Socks", "category": "Accessories", "brand": "Nike", "price": 400.0, "is_active": True},
        {"product_id": "p_tshirt", "tenant_id": "tenant-sports", "name": "Dri-Fit T-Shirt", "category": "Apparel", "brand": "Nike", "price": 1200.0, "is_active": True},
        {"product_id": "p_watch", "tenant_id": "tenant-sports", "name": "Sports Watch", "category": "Accessories", "brand": "Garmin", "price": 15000.0, "is_active": True},
    ])

    orders = pd.DataFrame([
        {"order_id": "o_hist_1", "tenant_id": "tenant-sports", "customer_id": "cust_returning", "order_status": "COMPLETED", "payment_status": "PAID"},
        {"order_id": "o_hist_2", "tenant_id": "tenant-sports", "customer_id": "cust_other", "order_status": "COMPLETED", "payment_status": "PAID"},
    ])

    order_items = pd.DataFrame([
        {"order_item_id": "i1", "tenant_id": "tenant-sports", "order_id": "o_hist_1", "product_id": "p_shoes", "quantity": 1},
        {"order_item_id": "i2", "tenant_id": "tenant-sports", "order_id": "o_hist_1", "product_id": "p_socks", "quantity": 1},
        {"order_item_id": "i3", "tenant_id": "tenant-sports", "order_id": "o_hist_2", "product_id": "p_shoes", "quantity": 1},
        {"order_item_id": "i4", "tenant_id": "tenant-sports", "order_id": "o_hist_2", "product_id": "p_tshirt", "quantity": 1},
    ])

    similar_service = SimilarProductsService(products)
    fbt_service = FrequentlyBoughtTogetherService(products, orders, order_items)
    pop_service = PopularityService(products, orders, order_items)
    cand_gen = CandidateGenerator(similar_service, fbt_service, pop_service)
    scorer = CandidateScorer()
    ranker = RecommendationRanker()
    personalized_service = PersonalizedRecommendationService(
        orders, order_items, cand_gen, scorer, ranker, pop_service
    )

    return personalized_service


def test_personalized_new_customer(personalized_setup):
    service = personalized_setup
    recs = service.get_personalized_recommendations("tenant-sports", "brand_new_customer", limit=3)

    assert len(recs) > 0
    # For a new customer, recommendations should provide popular items
    assert any("Popular" in r.reason or "shoppers" in r.reason for r in recs)


def test_personalized_returning_customer(personalized_setup):
    service = personalized_setup
    recs = service.get_personalized_recommendations("tenant-sports", "cust_returning", limit=3)

    assert len(recs) > 0
    rec_ids = [r.product_id for r in recs]
    # Previously bought p_shoes and p_socks, so should recommend items like p_tshirt or similar items
    assert "p_shoes" not in rec_ids or len(recs) <= 1
