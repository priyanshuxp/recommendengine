from collections import defaultdict
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import logging

from core.schemas import RecommendationItem

logger = logging.getLogger(__name__)


class FrequentlyBoughtTogetherService:
    """
    Frequently Bought Together (FBT) Recommendation Service.
    Uses association rule mining (Support, Confidence, Lift) for mature stores.
    Supports privacy-safe Cross-Tenant Transfer for cold-start tenants with eligible donor stores.
    Gracefully returns empty list if no statistical backing exists.
    """

    def __init__(
        self,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        order_items_df: pd.DataFrame,
    ):
        self.products_df = products_df.copy()
        self.orders_df = orders_df.copy()
        self.order_items_df = order_items_df.copy()
        self._rules_cache: Dict[str, pd.DataFrame] = {}
        self._co_occurrence_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._category_co_occurrence_cache: Dict[str, Dict[str, Dict[str, int]]] = {}
        self.tenant_similarity_service = None
        self.popularity_service = None

    def set_cross_tenant_services(self, tenant_similarity_service, popularity_service):
        """Inject tenant similarity and popularity services for cold-start cross-tenant transfer."""
        self.tenant_similarity_service = tenant_similarity_service
        self.popularity_service = popularity_service

    def _filter_valid_orders(self, tenant_id: str) -> pd.DataFrame:
        """Filter successful/completed orders for the tenant."""
        tenant_orders = self.orders_df[self.orders_df["tenant_id"] == tenant_id]
        valid_status = {"paid", "completed", "delivered", "success"}
        conditions = []
        if "payment_status" in tenant_orders.columns:
            conditions.append(tenant_orders["payment_status"].astype(str).str.lower().isin(valid_status))
        if "order_status" in tenant_orders.columns:
            conditions.append(tenant_orders["order_status"].astype(str).str.lower().isin(valid_status))
        if conditions:
            mask = conditions[0]
            for cond in conditions[1:]:
                mask = mask | cond
            tenant_orders = tenant_orders[mask]
        return tenant_orders

    def _build_tenant_fbt_rules(self, tenant_id: str):
        """Build association rules and pairwise statistics for a tenant."""
        if tenant_id in self._rules_cache:
            return

        valid_orders = self._filter_valid_orders(tenant_id)
        if valid_orders.empty:
            self._rules_cache[tenant_id] = pd.DataFrame()
            self._co_occurrence_cache[tenant_id] = {}
            self._category_co_occurrence_cache[tenant_id] = {}
            return

        items = self.order_items_df[
            (self.order_items_df["tenant_id"] == tenant_id) &
            (self.order_items_df["order_id"].isin(valid_orders["order_id"]))
        ][["order_id", "product_id"]]

        if items.empty:
            self._rules_cache[tenant_id] = pd.DataFrame()
            self._co_occurrence_cache[tenant_id] = {}
            self._category_co_occurrence_cache[tenant_id] = {}
            return

        total_orders = items["order_id"].nunique()
        if total_orders < 2:
            self._rules_cache[tenant_id] = pd.DataFrame()
            self._co_occurrence_cache[tenant_id] = {}
            self._category_co_occurrence_cache[tenant_id] = {}
            return

        # Precompute co-occurrences and support/confidence/lift
        order_groups = items.groupby("order_id")["product_id"].apply(set)
        product_order_counts = defaultdict(int)
        pair_counts = defaultdict(lambda: defaultdict(int))

        for order_prods in order_groups:
            if len(order_prods) < 2:
                for p in order_prods:
                    product_order_counts[p] += 1
                continue
            prod_list = list(order_prods)
            for i, p1 in enumerate(prod_list):
                product_order_counts[p1] += 1
                for p2 in prod_list[i + 1:]:
                    pair_counts[p1][p2] += 1
                    pair_counts[p2][p1] += 1

        stats: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
        for p1, neighbors in pair_counts.items():
            supp_a = product_order_counts[p1] / total_orders
            for p2, count_ab in neighbors.items():
                supp_b = product_order_counts[p2] / total_orders
                supp_ab = count_ab / total_orders
                conf_ab = count_ab / product_order_counts[p1] if product_order_counts[p1] > 0 else 0
                lift_ab = supp_ab / (supp_a * supp_b) if (supp_a * supp_b) > 0 else 1.0

                stats[p1][p2] = {
                    "count": count_ab,
                    "support": supp_ab,
                    "confidence": conf_ab,
                    "lift": lift_ab,
                }

        self._co_occurrence_cache[tenant_id] = stats
        self._rules_cache[tenant_id] = pd.DataFrame()

        # Build high-level category-to-category co-occurrence for cross-tenant transfer
        cat_map = dict(zip(self.products_df["product_id"], self.products_df["category"].astype(str).str.lower()))
        cat_pairs = defaultdict(lambda: defaultdict(int))
        for p1, neighbors in pair_counts.items():
            c1 = cat_map.get(p1)
            if not c1:
                continue
            for p2, cnt in neighbors.items():
                c2 = cat_map.get(p2)
                if c2 and c1 != c2:
                    cat_pairs[c1][c2] += cnt
        self._category_co_occurrence_cache[tenant_id] = cat_pairs

    def _cross_tenant_fallback(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ) -> List[RecommendationItem]:
        """
        Cross-Tenant Cold-Start Fallback:
        Borrows category-level complementary patterns from mature donor stores in the same industry.
        Returns empty list if no eligible donor exists.
        """
        if not self.tenant_similarity_service:
            return []

        # Find eligible established donor stores in the same industry
        eligible_donors = self.tenant_similarity_service.find_eligible_similar_tenants(tenant_id)
        if not eligible_donors:
            return []

        donor_id = eligible_donors[0][0]
        self._build_tenant_fbt_rules(donor_id)
        donor_cat_pairs = self._category_co_occurrence_cache.get(donor_id, {})
        if not donor_cat_pairs:
            return []

        target_rows = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["product_id"] == product_id)
        ]
        if target_rows.empty:
            return []

        target_cat = str(target_rows.iloc[0].get("category", "")).lower()

        matched_donor_cats = []
        for d_cat, complements in donor_cat_pairs.items():
            if d_cat in target_cat or any(w in d_cat for w in target_cat.split() if len(w) > 3):
                matched_donor_cats.append(complements)

        if not matched_donor_cats:
            return []

        top_comp_cats = defaultdict(int)
        for comp_dict in matched_donor_cats:
            for c, cnt in comp_dict.items():
                top_comp_cats[c] += cnt

        sorted_comp_cats = sorted(top_comp_cats.keys(), key=lambda c: top_comp_cats[c], reverse=True)

        tenant_prods = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["product_id"] != product_id) &
            (self.products_df["is_active"] != False)
        ].copy()

        recommendations = []
        for comp_cat in sorted_comp_cats:
            if len(recommendations) >= limit:
                break
            matching = tenant_prods[
                tenant_prods["category"].astype(str).str.lower().str.contains(comp_cat, regex=False) |
                tenant_prods["subcategory"].astype(str).str.lower().str.contains(comp_cat, regex=False)
            ]
            if matching.empty:
                words = [w for w in comp_cat.split() if len(w) > 4]
                for w in words:
                    matching = tenant_prods[tenant_prods["category"].astype(str).str.lower().str.contains(w, regex=False)]
                    if not matching.empty:
                        break

            for _, row in matching.head(2).iterrows():
                pid = str(row["product_id"])
                if any(r.product_id == pid for r in recommendations):
                    continue
                recommendations.append(
                    RecommendationItem(
                        product_id=pid,
                        score=0.75,
                        reason=f"Frequently bought together (Learned from established store demand in {row.get('category')})",
                        name=str(row.get("name", "")),
                        category=str(row.get("category", "")),
                        price=float(row.get("price", 0.0)),
                    )
                )
                if len(recommendations) >= limit:
                    break

        return recommendations

    def get_frequently_bought_together(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ) -> List[RecommendationItem]:
        self._build_tenant_fbt_rules(tenant_id)
        tenant_stats = self._co_occurrence_cache.get(tenant_id, {})

        if product_id not in tenant_stats or not tenant_stats[product_id]:
            return self._cross_tenant_fallback(tenant_id, product_id, limit=limit)

        neighbors = tenant_stats[product_id]
        if not neighbors:
            return self._cross_tenant_fallback(tenant_id, product_id, limit=limit)

        tenant_products = self.products_df[
            (self.products_df["tenant_id"] == tenant_id)
        ].set_index("product_id")

        candidates = []
        max_lift = max((m["lift"] for m in neighbors.values()), default=1.0)

        for other_pid, metrics in neighbors.items():
            if other_pid not in tenant_products.index:
                continue

            prod_row = tenant_products.loc[other_pid]
            is_active = True
            if "is_active" in prod_row:
                is_active = str(prod_row["is_active"]).lower() in ["true", "1", "yes"]
            if not is_active:
                continue

            norm_lift = min(metrics["lift"] / max(max_lift, 1.0), 1.0)
            score = round(0.5 * metrics["confidence"] + 0.5 * norm_lift, 4)
            reason = f"Frequently bought together ({metrics['count']} shared orders, Lift: {metrics['lift']:.2f})"

            candidates.append({
                "product_id": other_pid,
                "score": score,
                "reason": reason,
                "name": str(prod_row.get("name", "")),
                "category": str(prod_row.get("category", "")),
                "price": float(prod_row.get("price", 0.0)),
                "lift": metrics["lift"],
                "count": metrics["count"],
            })

        candidates.sort(key=lambda x: (x["lift"], x["count"], x["score"]), reverse=True)
        top_candidates = candidates[:limit]

        return [
            RecommendationItem(
                product_id=c["product_id"],
                score=c["score"],
                reason=c["reason"],
                name=c["name"],
                category=c["category"],
                price=c["price"],
            )
            for c in top_candidates
        ]
