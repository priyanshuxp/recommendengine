from typing import List, Dict, Set
import pandas as pd

from core.services.similar_products import SimilarProductsService
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.popular_products import PopularityService


class CandidateGenerator:
    """
    Generates candidate products from multiple recommendation channels:
    1. Content-based (similar to customer's purchased products)
    2. Frequently Bought Together (from customer's recent cart/order items)
    3. Popularity (trending/top items in tenant)
    """

    def __init__(
        self,
        similar_service: SimilarProductsService,
        fbt_service: FrequentlyBoughtTogetherService,
        popularity_service: PopularityService,
    ):
        self.similar_service = similar_service
        self.fbt_service = fbt_service
        self.popularity_service = popularity_service

    def generate_candidates(
        self,
        tenant_id: str,
        purchased_product_ids: List[str],
        limit_per_source: int = 10,
    ) -> List[Dict]:
        """
        Gathers candidate recommendations across sources and returns raw candidate records with sources.
        """
        candidates: Dict[str, Dict] = {}
        purchased_set = set(purchased_product_ids)

        # 1. Content-based candidates from recent purchases
        for pid in purchased_product_ids[-3:]:
            similars = self.similar_service.get_similar_products(tenant_id, pid, limit=limit_per_source)
            for item in similars:
                if item.product_id in purchased_set:
                    continue
                if item.product_id not in candidates:
                    candidates[item.product_id] = {
                        "product_id": item.product_id,
                        "content_score": item.score,
                        "fbt_score": 0.0,
                        "popularity_score": 0.0,
                        "sources": ["content"],
                        "reasons": [f"Similar to items you purchased ({item.reason})"],
                        "name": item.name,
                        "category": item.category,
                        "price": item.price,
                    }
                else:
                    candidates[item.product_id]["content_score"] = max(
                        candidates[item.product_id]["content_score"], item.score
                    )
                    candidates[item.product_id]["sources"].append("content")

        # 2. Frequently Bought Together candidates from recent purchases
        for pid in purchased_product_ids[-3:]:
            fbts = self.fbt_service.get_frequently_bought_together(tenant_id, pid, limit=limit_per_source)
            for item in fbts:
                if item.product_id in purchased_set:
                    continue
                if item.product_id not in candidates:
                    candidates[item.product_id] = {
                        "product_id": item.product_id,
                        "content_score": 0.0,
                        "fbt_score": item.score,
                        "popularity_score": 0.0,
                        "sources": ["fbt"],
                        "reasons": ["Frequently bought with your previous items"],
                        "name": item.name,
                        "category": item.category,
                        "price": item.price,
                    }
                else:
                    candidates[item.product_id]["fbt_score"] = max(
                        candidates[item.product_id]["fbt_score"], item.score
                    )
                    candidates[item.product_id]["sources"].append("fbt")
                    candidates[item.product_id]["reasons"].append("Frequently bought with your items")

        # 3. Popularity candidates for exploration and catalog coverage
        populars = self.popularity_service.get_tenant_popular_products(tenant_id, limit=limit_per_source)
        for item in populars:
            if item.product_id in purchased_set:
                continue
            if item.product_id not in candidates:
                candidates[item.product_id] = {
                    "product_id": item.product_id,
                    "content_score": 0.0,
                    "fbt_score": 0.0,
                    "popularity_score": item.score,
                    "sources": ["popularity"],
                    "reasons": ["Popular product in this store"],
                    "name": item.name,
                    "category": item.category,
                    "price": item.price,
                }
            else:
                candidates[item.product_id]["popularity_score"] = item.score
                candidates[item.product_id]["sources"].append("popularity")

        return list(candidates.values())
