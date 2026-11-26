from typing import Dict, List, Set, Any
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluates recommendation models using standard offline metrics:
    - Precision@K
    - Recall@K
    - Hit Rate@K
    - NDCG@K
    - Catalog Coverage
    - Comparison against Popularity Baseline
    """

    def __init__(self, k: int = 5):
        self.k = k

    def compute_precision_at_k(self, recommended: List[str], ground_truth: Set[str]) -> float:
        if not recommended or not ground_truth:
            return 0.0
        top_k = recommended[:self.k]
        hits = len(set(top_k) & ground_truth)
        return hits / float(self.k)

    def compute_recall_at_k(self, recommended: List[str], ground_truth: Set[str]) -> float:
        if not recommended or not ground_truth:
            return 0.0
        top_k = recommended[:self.k]
        hits = len(set(top_k) & ground_truth)
        return hits / float(len(ground_truth))

    def compute_hit_rate_at_k(self, recommended: List[str], ground_truth: Set[str]) -> float:
        if not recommended or not ground_truth:
            return 0.0
        top_k = recommended[:self.k]
        return 1.0 if len(set(top_k) & ground_truth) > 0 else 0.0

    def compute_ndcg_at_k(self, recommended: List[str], ground_truth: Set[str]) -> float:
        if not recommended or not ground_truth:
            return 0.0
        top_k = recommended[:self.k]
        dcg = 0.0
        for i, item in enumerate(top_k):
            if item in ground_truth:
                dcg += 1.0 / np.log2(i + 2)  # i is 0-indexed, so rank is i+1, log2(rank+1) is log2(i+2)

        # Ideal DCG
        ideal_hits = min(len(ground_truth), self.k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
        return dcg / idcg if idcg > 0 else 0.0

    def evaluate_model(
        self,
        recommend_fn,
        test_interactions: List[Dict[str, Any]],
        all_product_ids: Set[str],
        baseline_fn=None,
    ) -> Dict[str, Any]:
        """
        Evaluate recommendation function against test interactions.
        test_interactions is a list of dicts: {"tenant_id": ..., "input_id": ..., "ground_truth": set(...)}
        """
        if not test_interactions:
            return {"status": "no_test_data"}

        model_precisions, model_recalls, model_hits, model_ndcgs = [], [], [], []
        base_precisions, base_recalls, base_hits, base_ndcgs = [], [], [], []
        all_recommended_items = set()

        for interaction in test_interactions:
            tid = interaction["tenant_id"]
            inp = interaction["input_id"]
            truth = interaction["ground_truth"]

            # Model prediction
            recs = recommend_fn(tid, inp, limit=self.k)
            rec_ids = [r.product_id if hasattr(r, "product_id") else r.get("product_id") for r in recs]
            all_recommended_items.update(rec_ids)

            model_precisions.append(self.compute_precision_at_k(rec_ids, truth))
            model_recalls.append(self.compute_recall_at_k(rec_ids, truth))
            model_hits.append(self.compute_hit_rate_at_k(rec_ids, truth))
            model_ndcgs.append(self.compute_ndcg_at_k(rec_ids, truth))

            # Baseline prediction if provided
            if baseline_fn:
                b_recs = baseline_fn(tid, inp, limit=self.k)
                b_rec_ids = [r.product_id if hasattr(r, "product_id") else r.get("product_id") for r in b_recs]
                base_precisions.append(self.compute_precision_at_k(b_rec_ids, truth))
                base_recalls.append(self.compute_recall_at_k(b_rec_ids, truth))
                base_hits.append(self.compute_hit_rate_at_k(b_rec_ids, truth))
                base_ndcgs.append(self.compute_ndcg_at_k(b_rec_ids, truth))

        coverage = len(all_recommended_items) / float(len(all_product_ids)) if all_product_ids else 0.0

        results = {
            f"precision@{self.k}": round(float(np.mean(model_precisions)), 4),
            f"recall@{self.k}": round(float(np.mean(model_recalls)), 4),
            f"hit_rate@{self.k}": round(float(np.mean(model_hits)), 4),
            f"ndcg@{self.k}": round(float(np.mean(model_ndcgs)), 4),
            "catalog_coverage": round(float(coverage), 4),
            "total_test_samples": len(test_interactions),
        }

        if baseline_fn:
            results["baseline_comparison"] = {
                f"popularity_precision@{self.k}": round(float(np.mean(base_precisions)), 4),
                f"popularity_recall@{self.k}": round(float(np.mean(base_recalls)), 4),
                f"popularity_hit_rate@{self.k}": round(float(np.mean(base_hits)), 4),
                f"popularity_ndcg@{self.k}": round(float(np.mean(base_ndcgs)), 4),
                f"improvement_over_baseline_pct": round(
                    float(
                        (np.mean(model_hits) - np.mean(base_hits)) / max(np.mean(base_hits), 1e-4) * 100
                    ),
                    2,
                ),
            }

        return results
