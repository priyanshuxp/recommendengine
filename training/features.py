from typing import Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
import logging

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """
    Generates feature representations, tenant profiles, and interaction matrices.
    Supports optional time-decay weighting for historical transactions.
    """

    def __init__(self, time_decay_half_life_days: float = 180.0):
        self.time_decay_half_life_days = time_decay_half_life_days

    def generate_product_features(self, products: pd.DataFrame) -> Dict[str, Any]:
        """Build text representations and TF-IDF feature vocabulary."""
        text_corpus = (
            products["category"].fillna("") + " " +
            products["subcategory"].fillna("") + " " +
            products["brand"].fillna("") + " " +
            products["description"].fillna("")
        ).str.lower().str.strip()

        vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        tfidf_matrix = vectorizer.fit_transform(text_corpus)

        return {
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "product_ids": products["product_id"].tolist(),
        }

    def generate_interaction_weights(self, orders: pd.DataFrame) -> pd.DataFrame:
        """Apply exponential time decay weighting so recent orders influence recommendations more."""
        orders_df = orders.copy()
        if "order_date" in orders_df.columns and not orders_df["order_date"].isnull().all():
            max_date = orders_df["order_date"].max()
            days_diff = (max_date - orders_df["order_date"]).dt.total_seconds() / (24 * 3600)
            decay_lambda = np.log(2) / max(self.time_decay_half_life_days, 1.0)
            orders_df["time_weight"] = np.exp(-decay_lambda * days_diff)
        else:
            orders_df["time_weight"] = 1.0
        return orders_df

    def build_features(self, data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        logger.info("Generating features from preprocessed datasets...")
        product_features = self.generate_product_features(data["products"])
        orders_weighted = self.generate_interaction_weights(data["orders"])

        return {
            "product_features": product_features,
            "orders_weighted": orders_weighted,
            "generated_at": datetime.utcnow().isoformat(),
        }
