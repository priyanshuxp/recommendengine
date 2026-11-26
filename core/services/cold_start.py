from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np
import logging

from core.config import settings
from core.schemas import RecommendationItem, ColdStartResponse
from core.services.tenant_similarity import TenantSimilarityService
from core.services.popular_products import PopularityService

logger = logging.getLogger(__name__)


class ColdStartService:
    """
    Cold-Start Recommendation Service for New Tenants.
    Utilizes privacy-safe aggregated cross-tenant knowledge from established similar tenants
    and transitions gradually to own-tenant knowledge as data matures.
    """

    def __init__(
        self,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        order_items_df: pd.DataFrame,
        similarity_service: TenantSimilarityService,
        popularity_service: PopularityService,
    ):
        self.products_df = products_df.copy()
        self.orders_df = orders_df.copy()
        self.order_items_df = order_items_df.copy()
        self.similarity_service = similarity_service
        self.popularity_service = popularity_service

    def determine_data_maturity(self, tenant_id: str) -> Tuple[str, float, float]:
        tenant_orders = self.orders_df[self.orders_df["tenant_id"] == tenant_id]
        order_count = len(tenant_orders)

        if order_count < settings.COLD_START_TIER_1_ORDERS:
            return (
                f"Tier 1 (Cold Start: 0-{settings.COLD_START_TIER_1_ORDERS} orders)",
                settings.COLD_START_TIER_1_CROSS_WEIGHT,
                1.0 - settings.COLD_START_TIER_1_CROSS_WEIGHT,
            )
        elif order_count < settings.COLD_START_TIER_2_ORDERS:
            return (
                f"Tier 2 (Emerging: {settings.COLD_START_TIER_1_ORDERS}-{settings.COLD_START_TIER_2_ORDERS} orders)",
                settings.COLD_START_TIER_2_CROSS_WEIGHT,
                1.0 - settings.COLD_START_TIER_2_CROSS_WEIGHT,
            )
        elif order_count < settings.COLD_START_TIER_3_ORDERS:
            return (
                f"Tier 3 (Maturing: {settings.COLD_START_TIER_2_ORDERS}-{settings.COLD_START_TIER_3_ORDERS} orders)",
                settings.COLD_START_TIER_3_CROSS_WEIGHT,
                1.0 - settings.COLD_START_TIER_3_CROSS_WEIGHT,
            )
        else:
            return (
                f"Tier 4 (Established: >{settings.COLD_START_TIER_3_ORDERS} orders)",
                settings.COLD_START_TIER_4_CROSS_WEIGHT,
                1.0 - settings.COLD_START_TIER_4_CROSS_WEIGHT,
            )

    def get_cold_start_recommendations(
        self,
        tenant_id: str,
        limit: int = 10,
    ) -> ColdStartResponse:
        tier_name, cross_weight, own_weight = self.determine_data_maturity(tenant_id)

        target_prods = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["is_active"] != False)
        ].copy()

        if target_prods.empty:
            return ColdStartResponse(
                tenant_id=tenant_id,
                is_cold_start=True,
                data_maturity_tier=tier_name,
                cross_tenant_weight=cross_weight,
                own_tenant_weight=own_weight,
                contributing_tenants=[],
                recommendations=[],
            )

        own_recommendations = self.popularity_service.get_tenant_popular_products(
            tenant_id=tenant_id,
            limit=len(target_prods),
        )
        own_score_map = {rec.product_id: rec.score for rec in own_recommendations}

        similar_tenants = self.similarity_service.find_eligible_similar_tenants(tenant_id)
        contributing_ids = [t[0] for t in similar_tenants]

        cross_score_map = {}
        if contributing_ids and cross_weight > 0.0:
            cat_pop_df = self.popularity_service.get_aggregated_category_popularity(contributing_ids)
            cat_share_map = dict(zip(cat_pop_df["category"].str.lower(), cat_pop_df["share"]))

            for _, row in target_prods.iterrows():
                pid = str(row["product_id"])
                p_cat = str(row.get("category", "")).lower()
                cat_score = cat_share_map.get(p_cat, 0.1)
                cross_score_map[pid] = float(np.clip(cat_score, 0.1, 1.0))
        else:
            for _, row in target_prods.iterrows():
                cross_score_map[str(row["product_id"])] = 0.0
            if not contributing_ids:
                cross_weight = 0.0
                own_weight = 1.0

        scored_products = []
        for _, row in target_prods.iterrows():
            pid = str(row["product_id"])
            c_score = cross_score_map.get(pid, 0.0)
            o_score = own_score_map.get(pid, 0.1)

            final_score = round(float((cross_weight * c_score) + (own_weight * o_score)), 4)

            reason_parts = []
            if cross_weight > 0.0 and contributing_ids:
                reason_parts.append(f"Cross-tenant category demand ({int(cross_weight * 100)}%)")
            if own_weight > 0.0:
                reason_parts.append(f"Own catalog performance ({int(own_weight * 100)}%)")
            reason = " + ".join(reason_parts) if reason_parts else "Catalog recommendation"

            scored_products.append(
                RecommendationItem(
                    product_id=pid,
                    score=final_score,
                    reason=reason,
                    name=str(row.get("name", "")),
                    category=str(row.get("category", "")),
                    price=float(row.get("price", 0.0)),
                )
            )

        scored_products.sort(key=lambda x: x.score, reverse=True)
        top_recommendations = scored_products[:limit]

        return ColdStartResponse(
            tenant_id=tenant_id,
            is_cold_start=(cross_weight > 0.0),
            data_maturity_tier=tier_name,
            cross_tenant_weight=round(cross_weight, 2),
            own_tenant_weight=round(own_weight, 2),
            contributing_tenants=contributing_ids,
            recommendations=top_recommendations,
        )
