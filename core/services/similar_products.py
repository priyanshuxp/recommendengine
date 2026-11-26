import numpy as np
import pandas as pd
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import logging

from core.schemas import RecommendationItem

logger = logging.getLogger(__name__)


class SimilarProductsService:
    """
    Content-Based Product Recommendation Service.
    Uses multi-field TF-IDF with title weighting and Cosine Similarity.
    Prevents bounces by surfacing substitutes and alternative products.
    Strictly scoped to a single tenant's catalog.
    """

    def __init__(self, products_df: pd.DataFrame):
        self.products_df = products_df.copy()
        self._preprocess()

    def _preprocess(self):
        if self.products_df.empty:
            return

        for col in ["name", "category", "subcategory", "brand", "description", "gender", "color", "material"]:
            if col not in self.products_df.columns:
                self.products_df[col] = ""
            else:
                self.products_df[col] = self.products_df[col].fillna("").astype(str)

        if "price" not in self.products_df.columns:
            self.products_df["price"] = 0.0
        else:
            self.products_df["price"] = pd.to_numeric(self.products_df["price"], errors="coerce").fillna(0.0)

        if "is_active" not in self.products_df.columns:
            self.products_df["is_active"] = True
        else:
            self.products_df["is_active"] = (
                self.products_df["is_active"].astype(str).str.lower().isin(["true", "1", "yes"])
            )

        # Weighted composite text representation:
        # Title (3x weight) + Subcategory (2x) + Category (2x) + Brand (1.5x) + Description
        self.products_df["content_text"] = (
            (self.products_df["name"] + " ") * 3 +
            (self.products_df["category"] + " ") * 2 +
            (self.products_df["subcategory"] + " ") * 2 +
            (self.products_df["brand"] + " ") * 2 +
            self.products_df["description"] + " " +
            self.products_df["color"] + " " +
            self.products_df["material"]
        ).str.strip().str.lower()

    def get_similar_products(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ) -> List[RecommendationItem]:
        tenant_products = self.products_df[
            (self.products_df["tenant_id"] == tenant_id) &
            (self.products_df["is_active"] == True)
        ].copy()

        if tenant_products.empty or len(tenant_products) <= 1:
            return []

        target_row = tenant_products[tenant_products["product_id"] == product_id]
        if target_row.empty:
            return []

        target_product = target_row.iloc[0]
        candidates = tenant_products[tenant_products["product_id"] != product_id].copy()
        if candidates.empty:
            return []

        # 1. Text Similarity via TF-IDF (unigrams + bigrams)
        all_texts = [target_product["content_text"]] + candidates["content_text"].tolist()
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=1500)
        tfidf_matrix = tfidf.fit_transform(all_texts)

        target_vector = tfidf_matrix[0:1]
        candidate_vectors = tfidf_matrix[1:]
        text_sims = cosine_similarity(target_vector, candidate_vectors)[0]

        # 2. Price Proximity (substitutes should be within sensible price brackets)
        target_price = float(target_product["price"])
        cand_prices = candidates["price"].values.astype(float)
        max_price = max(target_price, np.max(cand_prices), 1.0)
        price_diff = np.abs(cand_prices - target_price) / max_price
        price_sims = np.clip(1.0 - price_diff, 0.0, 1.0)

        # Final Score: 85% Semantic Text Match + 15% Price Proximity
        final_scores = (0.85 * text_sims) + (0.15 * price_sims)
        candidates["score"] = np.round(final_scores, 4)

        top_candidates = candidates.sort_values(by="score", ascending=False).head(limit)

        recommendations = []
        for _, row in top_candidates.iterrows():
            reason = f"Alternative {row['category']} product"
            if row.get("brand") and row["brand"] == target_product.get("brand"):
                reason = f"Same brand ({row['brand']}) & similar style"
            elif row.get("subcategory") and row["subcategory"] == target_product.get("subcategory"):
                reason = f"Similar {row['subcategory']} option"

            recommendations.append(
                RecommendationItem(
                    product_id=str(row["product_id"]),
                    score=float(row["score"]),
                    reason=reason,
                    name=str(row.get("name", "")),
                    category=str(row.get("category", "")),
                    price=float(row.get("price", 0.0)),
                )
            )

        return recommendations
