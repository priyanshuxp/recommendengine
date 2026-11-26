from collections import defaultdict
from typing import List, Optional, Set
import numpy as np
import pandas as pd
import logging

from core.schemas import RecommendationItem
from core.services.fbt import FrequentlyBoughtTogetherService
from core.services.popular_products import PopularityService

logger = logging.getLogger(__name__)


class InCartUpsellService:
    """
    In-Cart Upsells / Add-Ons Service.
    Optimized for Cart Drawer, Slide-out Cart, and Checkout Preview.
    Focuses on impulse add-ons, complementary accessories, and price-tier ratios.
    Strictly scoped to a single tenant.
    """

    def __init__(
        self,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        order_items_df: pd.DataFrame,
        fbt_service: FrequentlyBoughtTogetherService,
        popularity_service: PopularityService,
    ):
        self.products_df = products_df.copy()
        self.orders_df = orders_df.copy()
        self.order_items_df = order_items_df.copy()
        self.fbt_service = fbt_service
        self.popularity_service = popularity_service

    def get_cart_upsells(
        self,
        tenant_id: str,
        cart_product_ids: List[str],
        limit: int = 4,
        max_price_ratio: float = 0.35,
    ) -> List[RecommendationItem]:
        """
        Generate complementary impulse add-ons based on the current cart contents.

        Parameters:
        - tenant_id: Scoped store tenant ID
        - cart_product_ids: List of product IDs currently in shopper's cart
        - limit: Maximum number of upsells to return (default: 4)
        - max_price_ratio: Impulse price threshold relative to cart total (default: 35%)
        """
        tenant_prods = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["is_active"] != False)
        ].copy()

        if tenant_prods.empty:
            return []

        prod_map = tenant_prods.set_index("product_id").to_dict(orient="index")
        cart_set: Set[str] = set(cart_product_ids)

        if not cart_product_ids:
            pop_items = self.popularity_service.get_tenant_popular_products(tenant_id, limit=limit)
            return [
                RecommendationItem(
                    product_id=p.product_id,
                    score=p.score,
                    reason="Trending store add-on",
                    name=p.name,
                    category=p.category,
                    price=p.price,
                )
                for p in pop_items
            ]

        # 1. Calculate Cart Total & Categories
        cart_items_info = [prod_map[pid] for pid in cart_product_ids if pid in prod_map]
        cart_total = sum(float(item.get("price", 0.0)) for item in cart_items_info)

        # Impulse price ceiling: add-on shouldn't exceed max_price_ratio of basket total (min ₹1,500 floor)
        impulse_ceiling = max(cart_total * max_price_ratio, 1500.0)

        candidate_scores = defaultdict(float)
        candidate_reasons = {}

        # 2. Gather Complementary Candidates from FBT for each item in cart
        for pid in cart_product_ids:
            fbt_recs = self.fbt_service.get_frequently_bought_together(tenant_id, pid, limit=6)
            for item in fbt_recs:
                if item.product_id in cart_set:
                    continue
                cand_info = prod_map.get(item.product_id)
                if not cand_info:
                    continue

                cand_price = float(cand_info.get("price", 0.0))
                # Disqualify items exceeding impulse ceiling (e.g. cannot upsell a laptop on a mouse)
                if cand_price > impulse_ceiling:
                    continue

                price_factor = 1.0 - (cand_price / max(impulse_ceiling, 1.0)) * 0.2
                score = item.score * 0.7 + price_factor * 0.3
                if score > candidate_scores[item.product_id]:
                    candidate_scores[item.product_id] = score
                    base_name = prod_map.get(pid, {}).get("name", "item in cart")
                    candidate_reasons[item.product_id] = f"Frequently added together with {base_name}"

        # 3. Category Complementary Boosts (e.g. Cables/Cases for Tech, Belts/Accessories for Fashion)
        accessory_keywords = ["cable", "charger", "adapter", "case", "sleeve", "mouse", "belt", "beanie", "bag", "socks", "accessories", "power delivery"]
        for pid, pinfo in prod_map.items():
            if pid in cart_set or pid in candidate_scores:
                continue

            cand_cat = str(pinfo.get("category", "")).lower()
            cand_subcat = str(pinfo.get("subcategory", "")).lower()
            cand_name = str(pinfo.get("name", "")).lower()
            cand_price = float(pinfo.get("price", 0.0))

            is_accessory = any(kw in cand_cat or kw in cand_subcat or kw in cand_name for kw in accessory_keywords)
            if is_accessory and cand_price <= impulse_ceiling:
                score = 0.45 * (1.0 - (cand_price / max(impulse_ceiling, 1.0)) * 0.2)
                candidate_scores[pid] = round(score, 4)
                candidate_reasons[pid] = "Popular impulse accessory for your order"

        # 4. Fallback if still low candidates
        if len(candidate_scores) < limit:
            popular = self.popularity_service.get_tenant_popular_products(tenant_id, limit=limit * 2)
            for p in popular:
                if p.product_id not in cart_set and p.product_id not in candidate_scores:
                    cand_info = prod_map.get(p.product_id)
                    if cand_info and float(cand_info.get("price", 0.0)) <= impulse_ceiling * 1.5:
                        candidate_scores[p.product_id] = p.score * 0.5
                        candidate_reasons[p.product_id] = "Trending add-on"

        # 5. Diversify Results (prevent returning 4 identical phone cases or 4 identical cables)
        sorted_pids = sorted(candidate_scores.keys(), key=lambda x: candidate_scores[x], reverse=True)
        final_recommendations = []
        seen_subcategories = set()

        for pid in sorted_pids:
            if len(final_recommendations) >= limit:
                break
            info = prod_map.get(pid)
            if not info:
                continue

            subcat = str(info.get("subcategory", info.get("category", ""))).lower()
            subcat_count = sum(1 for s in seen_subcategories if s == subcat)
            if subcat_count >= 2:
                continue

            seen_subcategories.add(subcat)
            final_recommendations.append(
                RecommendationItem(
                    product_id=pid,
                    score=round(candidate_scores[pid], 4),
                    reason=candidate_reasons.get(pid, "Recommended cart add-on"),
                    name=str(info.get("name", "")),
                    category=str(info.get("category", "")),
                    price=float(info.get("price", 0.0)),
                )
            )

        return final_recommendations
