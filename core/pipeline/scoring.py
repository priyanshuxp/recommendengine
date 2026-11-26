from typing import List, Dict
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class CandidateScorer:
    """
    Scores candidates using weighted combination and Scikit-learn feature normalization.
    """

    def __init__(
        self,
        content_weight: float = 0.40,
        fbt_weight: float = 0.35,
        popularity_weight: float = 0.25,
    ):
        self.content_weight = content_weight
        self.fbt_weight = fbt_weight
        self.popularity_weight = popularity_weight

    def score_candidates(self, candidates: List[Dict]) -> List[Dict]:
        if not candidates:
            return []

        content_scores = np.array([c.get("content_score", 0.0) for c in candidates])
        fbt_scores = np.array([c.get("fbt_score", 0.0) for c in candidates])
        pop_scores = np.array([c.get("popularity_score", 0.0) for c in candidates])

        scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        matrix = np.column_stack([content_scores, fbt_scores, pop_scores])
        norm_matrix = scaler.fit_transform(matrix)

        weights = np.array([self.content_weight, self.fbt_weight, self.popularity_weight])
        final_scores = np.dot(norm_matrix, weights)

        for i, candidate in enumerate(candidates):
            candidate["final_score"] = round(float(final_scores[i]), 4)

        return candidates
