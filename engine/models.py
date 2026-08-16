from dataclasses import dataclass


@dataclass(frozen=True)
class Recommendation:
    """
    Represents a single recommended product.
    """

    product_id: str
    score: float
    reason: str