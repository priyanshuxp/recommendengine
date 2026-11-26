from typing import List, Dict
from core.schemas import RecommendationItem


class RecommendationRanker:
    """
    Ranks scored candidates, applies explainable reasoning, and returns top-K items.
    """

    def rank(self, scored_candidates: List[Dict], limit: int = 10) -> List[RecommendationItem]:
        if not scored_candidates:
            return []

        sorted_candidates = sorted(
            scored_candidates,
            key=lambda x: x.get("final_score", 0.0),
            reverse=True,
        )

        results = []
        for c in sorted_candidates[:limit]:
            sources = c.get("sources", [])
            if "content" in sources and "fbt" in sources:
                reason = "Matches your style preferences & frequently bought with your items"
            elif "fbt" in sources:
                reason = "Frequently bought with products from your orders"
            elif "content" in sources:
                reason = "Similar to products you have previously bought"
            else:
                reason = "Popular trending item among store customers"

            results.append(
                RecommendationItem(
                    product_id=c["product_id"],
                    score=c.get("final_score", 0.0),
                    reason=reason,
                    name=c.get("name"),
                    category=c.get("category"),
                    price=c.get("price"),
                )
            )

        return results
