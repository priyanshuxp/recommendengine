from typing import List, Optional, Dict, Any
import pandas as pd
import logging

from core.schemas import RecommendationItem, ColdStartResponse
from core.services.popular_products import PopularityService
from core.services.similar_products import SimilarProductsService
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.in_cart_upsells import InCartUpsellService
from core.services.personalized import PersonalizedRecommendationService
from core.services.cold_start import ColdStartService
from core.services.tenant_similarity import TenantSimilarityService
from core.pipeline.candidate_generation import CandidateGenerator
from core.pipeline.scoring import CandidateScorer
from core.pipeline.ranking import RecommendationRanker

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Unified Production Engine for VendoKit Multi-Tenant Recommendations.
    Provides all 5 core storefront recommendation capabilities:
      1. Popular Products (Storewide & Category)
      2. Similar Products (PDP Alternative / Substitutes)
      3. Frequently Bought Together (AOV Multi-Item Bundles)
      4. In-Cart Upsells (Cart Drawer / Checkout Impulse Add-Ons)
      5. Personalized / Recents (Returning Shopper Affinity)
      + Cross-Tenant Cold-Start Transfer & Insights
    """

    def __init__(
        self,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        order_items_df: pd.DataFrame,
        tenants_df: Optional[pd.DataFrame] = None,
        customers_df: Optional[pd.DataFrame] = None,
    ):
        self.products_df = products_df
        self.orders_df = orders_df
        self.order_items_df = order_items_df
        self.tenants_df = tenants_df if tenants_df is not None else pd.DataFrame()
        self.customers_df = customers_df if customers_df is not None else pd.DataFrame()

        self._init_services()

    def _init_services(self):
        """Instantiate and interconnect all recommendation sub-services."""
        # 1. Popularity Service
        self.popularity_service = PopularityService(
            self.products_df,
            self.orders_df,
            self.order_items_df,
        )

        # 2. Similar Products Service
        self.similar_service = SimilarProductsService(self.products_df)

        # 3. Frequently Bought Together Service
        self.fbt_service = FrequentlyBoughtTogetherService(
            self.products_df,
            self.orders_df,
            self.order_items_df,
        )

        # 4. In-Cart Upsell Service
        self.upsell_service = InCartUpsellService(
            self.products_df,
            self.orders_df,
            self.order_items_df,
            self.fbt_service,
            self.popularity_service,
        )

        # 5. Tenant Similarity & Cold-Start Services
        self.tenant_similarity_service = None
        self.cold_start_service = None

        if not self.tenants_df.empty:
            self.tenant_similarity_service = TenantSimilarityService(
                self.tenants_df,
                self.products_df,
                self.orders_df,
                self.customers_df,
            )
            self.cold_start_service = ColdStartService(
                self.products_df,
                self.orders_df,
                self.order_items_df,
                self.tenant_similarity_service,
                self.popularity_service,
            )
            # Connect cross-tenant transfer into FBT
            self.fbt_service.set_cross_tenant_services(
                self.tenant_similarity_service,
                self.popularity_service,
            )

        # 6. Personalized Hybrid Service
        candidate_gen = CandidateGenerator(
            self.similar_service,
            self.fbt_service,
            self.popularity_service,
        )
        scorer = CandidateScorer()
        ranker = RecommendationRanker()

        self.personalized_service = PersonalizedRecommendationService(
            self.orders_df,
            self.order_items_df,
            candidate_gen,
            scorer,
            ranker,
            self.popularity_service,
        )

    # -------------------------------------------------------------
    # 1. Popular Products (Homepage / Category Pages)
    # -------------------------------------------------------------
    def get_popular_products(
        self,
        tenant_id: str,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[RecommendationItem]:
        return self.popularity_service.get_tenant_popular_products(
            tenant_id=tenant_id,
            category=category,
            limit=limit,
        )

    # -------------------------------------------------------------
    # 2. Similar Products (PDP Alternative / Substitutes)
    # -------------------------------------------------------------
    def get_similar_products(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ) -> List[RecommendationItem]:
        return self.similar_service.get_similar_products(
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )

    # -------------------------------------------------------------
    # 3. Frequently Bought Together (Below "Add to Cart")
    # -------------------------------------------------------------
    def get_frequently_bought_together(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 3,
    ) -> List[RecommendationItem]:
        return self.fbt_service.get_frequently_bought_together(
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )

    # -------------------------------------------------------------
    # 4. In-Cart Upsells (Cart Drawer / Checkout Impulse Add-Ons)
    # -------------------------------------------------------------
    def get_cart_upsells(
        self,
        tenant_id: str,
        cart_product_ids: List[str],
        limit: int = 4,
        max_price_ratio: float = 0.35,
    ) -> List[RecommendationItem]:
        return self.upsell_service.get_cart_upsells(
            tenant_id=tenant_id,
            cart_product_ids=cart_product_ids,
            limit=limit,
            max_price_ratio=max_price_ratio,
        )

    # -------------------------------------------------------------
    # 5. Personalized / Recents (Returning Shopper Affinity)
    # -------------------------------------------------------------
    def get_personalized(
        self,
        tenant_id: str,
        customer_id: str,
        limit: int = 10,
    ) -> List[RecommendationItem]:
        return self.personalized_service.get_personalized_recommendations(
            tenant_id=tenant_id,
            customer_id=customer_id,
            limit=limit,
        )

    # -------------------------------------------------------------
    # Cold-Start Insights (Tenant Maturity & Transfer Status)
    # -------------------------------------------------------------
    def get_cold_start_insights(
        self,
        tenant_id: str,
        limit: int = 10,
    ) -> ColdStartResponse:
        if not self.cold_start_service:
            return ColdStartResponse(
                tenant_id=tenant_id,
                is_cold_start=False,
                data_maturity_tier="Not configured",
                cross_tenant_weight=0.0,
                own_tenant_weight=1.0,
                contributing_tenants=[],
                recommendations=[],
            )
        return self.cold_start_service.get_cold_start_recommendations(
            tenant_id=tenant_id,
            limit=limit,
        )
