from typing import List, Optional
import pandas as pd
import numpy as np

from core.schemas import RecommendationItem


class PopularityService:
    """
    Computes tenant-scoped product popularity and cross-tenant aggregate popularity.
    Factors in order counts, customer unique count, and total quantity.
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
        self._popularity_cache = {}

    def get_tenant_popular_products(
        self,
        tenant_id: str,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[RecommendationItem]:
        # Filter items for tenant
        items = self.order_items_df[self.order_items_df["tenant_id"] == tenant_id]
        tenant_prods = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["is_active"] != False)
        ].copy()

        if category and not tenant_prods.empty:
            cat_match = tenant_prods[tenant_prods["category"].astype(str).str.lower() == category.lower()]
            if not cat_match.empty:
                tenant_prods = cat_match

        if tenant_prods.empty:
            return []

        if items.empty:
            # Fallback to catalog featured products if no orders yet
            sample_prods = tenant_prods.head(limit)
            return [
                RecommendationItem(
                    product_id=str(row["product_id"]),
                    score=0.5,
                    reason="Catalog feature product",
                    name=str(row.get("name", "")),
                    category=str(row.get("category", "")),
                    price=float(row.get("price", 0.0)),
                )
                for _, row in sample_prods.iterrows()
            ]

        # Calculate metrics per product
        stats = items.groupby("product_id").agg(
            order_count=("order_id", "nunique"),
            total_qty=("quantity", "sum"),
        ).reset_index()

        merged = tenant_prods.merge(stats, on="product_id", how="left")
        merged["order_count"] = merged["order_count"].fillna(0)
        merged["total_qty"] = merged["total_qty"].fillna(0)

        max_orders = merged["order_count"].max()
        max_qty = merged["total_qty"].max()

        norm_orders = merged["order_count"] / max(max_orders, 1)
        norm_qty = merged["total_qty"] / max(max_qty, 1)

        merged["score"] = np.round(0.6 * norm_orders + 0.4 * norm_qty, 4)
        top = merged.sort_values(by="score", ascending=False).head(limit)

        return [
            RecommendationItem(
                product_id=str(row["product_id"]),
                score=float(row["score"]),
                reason=f"Popular item ({int(row['order_count'])} orders)",
                name=str(row.get("name", "")),
                category=str(row.get("category", "")),
                price=float(row.get("price", 0.0)),
            )
            for _, row in top.iterrows()
        ]

    def get_aggregated_category_popularity(self, contributing_tenant_ids: List[str]) -> pd.DataFrame:
        """
        Privacy-safe aggregate category popularity across contributing tenants.
        Only aggregates category names and frequency. Zero customer/product PII.
        """
        if not contributing_tenant_ids:
            return pd.DataFrame(columns=["category", "order_count", "share"])

        # Join items with products for category
        items = self.order_items_df[self.order_items_df["tenant_id"].isin(contributing_tenant_ids)]
        prods = self.products_df[self.products_df["tenant_id"].isin(contributing_tenant_ids)][["product_id", "category"]]

        if items.empty or prods.empty:
            return pd.DataFrame(columns=["category", "order_count", "share"])

        joined = items.merge(prods, on="product_id", how="inner")
        cat_counts = joined.groupby("category")["order_id"].nunique().reset_index()
        cat_counts.columns = ["category", "order_count"]

        total_orders = cat_counts["order_count"].sum()
        cat_counts["share"] = cat_counts["order_count"] / max(total_orders, 1)
        cat_counts = cat_counts.sort_values(by="share", ascending=False)

        return cat_counts
