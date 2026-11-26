from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import settings

logger = logging.getLogger(__name__)


class TenantSimilarityService:
    """
    Builds tenant profiles and computes cross-tenant similarity.
    Evaluates eligibility thresholds for contributing tenants.
    """

    def __init__(
        self,
        tenants_df: pd.DataFrame,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        customers_df: pd.DataFrame,
    ):
        self.tenants_df = tenants_df.copy()
        self.products_df = products_df.copy()
        self.orders_df = orders_df.copy()
        self.customers_df = customers_df.copy()
        self._profiles: Dict[str, dict] = {}
        self._build_profiles()

    def _build_profiles(self):
        """Build descriptive profile for each tenant."""
        for _, tenant in self.tenants_df.iterrows():
            tid = str(tenant["tenant_id"])
            industry = str(tenant.get("industry", "") or "").lower()
            state = str(tenant.get("state", "") or "").lower()
            city = str(tenant.get("city", "") or "").lower()

            t_prods = self.products_df[self.products_df["tenant_id"] == tid]
            categories = " ".join(t_prods["category"].dropna().astype(str).str.lower().tolist()) if "category" in t_prods else ""
            subcategories = " ".join(t_prods["subcategory"].dropna().astype(str).str.lower().tolist()) if "subcategory" in t_prods else ""
            brands = " ".join(t_prods["brand"].dropna().astype(str).str.lower().tolist()) if "brand" in t_prods else ""

            num_products = len(t_prods)
            num_orders = len(self.orders_df[self.orders_df["tenant_id"] == tid])
            num_customers = len(self.customers_df[self.customers_df["tenant_id"] == tid])

            avg_price = float(t_prods["price"].mean()) if not t_prods.empty and "price" in t_prods else 0.0

            profile_text = f"{industry} {categories} {subcategories} {brands} {state} {city}".strip()

            self._profiles[tid] = {
                "tenant_id": tid,
                "tenant_name": tenant.get("tenant_name", ""),
                "industry": industry,
                "profile_text": profile_text,
                "num_products": num_products,
                "num_orders": num_orders,
                "num_customers": num_customers,
                "avg_price": avg_price,
            }

    def is_eligible_contributor(self, tenant_id: str) -> bool:
        """
        Check if a tenant satisfies minimum volume thresholds to contribute knowledge.
        Configurable via settings.
        """
        profile = self._profiles.get(tenant_id)
        if not profile:
            return False

        return (
            profile["num_customers"] >= settings.MIN_TENANT_CUSTOMERS and
            profile["num_orders"] >= settings.MIN_TENANT_ORDERS and
            profile["num_products"] >= settings.MIN_TENANT_PRODUCTS
        )

    def compute_similarity(self, tenant_a: str, tenant_b: str) -> float:
        """Compute pairwise similarity between two tenants using Scikit-learn TF-IDF and Cosine Similarity."""
        if tenant_a == tenant_b:
            return 1.0

        prof_a = self._profiles.get(tenant_a)
        prof_b = self._profiles.get(tenant_b)

        if not prof_a or not prof_b:
            return 0.0

        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            tfidf = vectorizer.fit_transform([prof_a["profile_text"], prof_b["profile_text"]])
            sim_matrix = cosine_similarity(tfidf[0:1], tfidf[1:2])
            text_sim = float(sim_matrix[0][0])
        except Exception:
            text_sim = 0.0

        if prof_a["industry"] and prof_b["industry"] and prof_a["industry"] == prof_b["industry"]:
            text_sim = max(text_sim, 0.5)

        max_p = max(prof_a["avg_price"], prof_b["avg_price"], 1.0)
        p_diff = abs(prof_a["avg_price"] - prof_b["avg_price"]) / max_p
        price_sim = max(0.0, 1.0 - p_diff)

        final_sim = 0.8 * text_sim + 0.2 * price_sim
        return round(float(np.clip(final_sim, 0.0, 1.0)), 4)

    def find_eligible_similar_tenants(
        self,
        target_tenant_id: str,
        threshold: Optional[float] = None,
    ) -> List[Tuple[str, float]]:
        min_thresh = threshold if threshold is not None else settings.TENANT_SIMILARITY_THRESHOLD
        results = []

        for tid, prof in self._profiles.items():
            if tid == target_tenant_id:
                continue
            if not self.is_eligible_contributor(tid):
                continue

            sim = self.compute_similarity(target_tenant_id, tid)
            if sim >= min_thresh:
                results.append((tid, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def get_tenant_profile(self, tenant_id: str) -> Optional[dict]:
        return self._profiles.get(tenant_id)
