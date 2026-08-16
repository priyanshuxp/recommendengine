from abc import ABC, abstractmethod


class RecommendationAlgorithm(ABC):
    """
    Base interface for all recommendation algorithms.

    Every recommendation algorithm must implement recommend().
    """

    @abstractmethod
    def recommend(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ):
        """
        Generate product recommendations.

        Args:
            tenant_id: Tenant requesting the recommendation.
            product_id: Current product.
            limit: Maximum number of recommendations.

        Returns:
            A list of Recommendation objects.
        """
        raise NotImplementedError