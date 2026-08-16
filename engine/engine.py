class RecommendationEngine:
    """
    Main entry point for the recommendation system.

    The engine delegates recommendation generation
    to the selected algorithm.
    """

    def __init__(self, algorithm):
        if algorithm is None:
            raise ValueError(
                "Recommendation algorithm cannot be None."
            )

        self.algorithm = algorithm

    def recommend(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ):
        """
        Generate recommendations using the configured algorithm.

        The caller does not need to know which algorithm
        is being used.
        """

        return self.algorithm.recommend(
            tenant_id=tenant_id,
            product_id=product_id,
            limit=limit,
        )