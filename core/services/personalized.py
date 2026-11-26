from typing import List, Optional
import pandas as pd
import logging

from core.schemas import RecommendationItem
from core.pipeline.candidate_generation import CandidateGenerator
from core.pipeline.scoring import CandidateScorer
from core.pipeline.ranking import RecommendationRanker
from core.services.popular_products import PopularityService

logger = logging.getLogger(__name__)


class PersonalizedRecommendationService:
    """
    Personalized Hybrid Recommendation Service for Customers.
    Combines: Content-based + FBT + Tenant Popularity + Customer Interaction History.
    Strictly scoped to a single tenant.
    """

    def __init__(
        self,
        orders_df: pd.DataFrame,
        order_items_df: pd.DataFrame,
        candidate_generator: CandidateGenerator,
        scorer: CandidateScorer,
        ranker: RecommendationRanker,
        popularity_service: PopularityService,
    ):
        self.orders_df = orders_df.copy()
        self.order_items_df = order_items_df.copy()
        self.candidate_generator = candidate_generator
        self.scorer = scorer
        self.ranker = ranker
        self.popularity_service = popularity_service

    def get_customer_purchase_history(self, tenant_id: str, customer_id: str) -> List[str]:
        """Fetch list of distinct product IDs purchased by the customer in this tenant."""
        cust_orders = self.orders_df[
            (self.orders_df["tenant_id"] == tenant_id) &
            (self.orders_df["customer_id"] == customer_id)
        ]
        if cust_orders.empty:
            return []

        cust_items = self.order_items_df[
            (self.order_items_df["tenant_id"] == tenant_id) &
            (self.order_items_df["order_id"].isin(cust_orders["order_id"]))
        ]
        if cust_items.empty:
            return []

        return cust_items["product_id"].unique().tolist()

    def get_personalized_recommendations(
        self,
        tenant_id: str,
        customer_id: str,
        limit: int = 10,
    ) -> List[RecommendationItem]:
        purchased_pids = self.get_customer_purchase_history(tenant_id, customer_id)

        if not purchased_pids:
            logger.info(f"Customer {customer_id} has no purchase history. Using tenant popular baseline.")
            popular_items = self.popularity_service.get_tenant_popular_products(tenant_id, limit=limit)
            return [
                RecommendationItem(
                    product_id=item.product_id,
                    score=item.score,
                    reason="Popular among shoppers (new customer discovery)",
                    name=item.name,
                    category=item.category,
                    price=item.price,
                )
                for item in popular_items
            ]

        candidates = self.candidate_generator.generate_candidates(
            tenant_id=tenant_id,
            purchased_product_ids=purchased_pids,
            limit_per_source=limit * 2,
        )

        if not candidates:
            return self.popularity_service.get_tenant_popular_products(tenant_id, limit=limit)

        scored_candidates = self.scorer.score_candidates(candidates)
        ranked_items = self.ranker.rank(scored_candidates, limit=limit)

        return ranked_items
