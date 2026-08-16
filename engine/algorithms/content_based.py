import math
import re

import pandas as pd

from engine.algorithms import RecommendationAlgorithm
from engine.models import Recommendation


class ContentBasedAlgorithm(RecommendationAlgorithm):
    """
    Content-Based Recommendation Algorithm.

    Recommends products that are similar to the current product
    based on product attributes.

    Features used:

        category
        subcategory
        brand
        description
        gender
        color
        size
        material
        price

    Tenant isolation is strictly enforced.

    A product from Tenant A can only be compared with products
    belonging to Tenant A.
    """

    # ---------------------------------------------------------
    # FEATURE WEIGHTS
    # ---------------------------------------------------------

    CATEGORY_WEIGHT = 0.30
    SUBCATEGORY_WEIGHT = 0.25
    BRAND_WEIGHT = 0.15
    DESCRIPTION_WEIGHT = 0.10
    GENDER_WEIGHT = 0.05
    COLOR_WEIGHT = 0.05
    SIZE_WEIGHT = 0.05
    MATERIAL_WEIGHT = 0.05

    # Price receives 5%.
    # The other feature weights add up to 95%.
    PRICE_WEIGHT = 0.05

    def __init__(self, products: pd.DataFrame):
        """
        Initialize the content-based recommendation algorithm.

        Args:
            products: Products dataframe loaded from products.csv.
        """

        self.products = products.copy()

        self._validate_columns()

        self._prepare_products()

    # =========================================================
    # VALIDATION
    # =========================================================

    def _validate_columns(self):
        """
        Validate that all required product columns exist.
        """

        required_columns = {
            "product_id",
            "tenant_id",
            "name",
            "category",
            "subcategory",
            "brand",
            "description",
            "gender",
            "color",
            "size",
            "material",
            "price",
            "is_active",
        }

        missing_columns = (
            required_columns
            - set(self.products.columns)
        )

        if missing_columns:
            raise ValueError(
                "Missing columns in products.csv: "
                f"{sorted(missing_columns)}"
            )

    # =========================================================
    # DATA PREPARATION
    # =========================================================

    def _prepare_products(self):
        """
        Prepare product data for similarity calculations.

        We don't modify the original dataframe.
        """

        # Convert price to numeric.
        self.products["price"] = pd.to_numeric(
            self.products["price"],
            errors="coerce",
        )

        # Missing prices become 0.
        self.products["price"] = (
            self.products["price"]
            .fillna(0.0)
        )

        # Prepare text fields.
        text_columns = [
            "name",
            "category",
            "subcategory",
            "brand",
            "description",
            "gender",
            "color",
            "size",
            "material",
        ]

        for column in text_columns:
            self.products[column] = (
                self.products[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    # =========================================================
    # TEXT NORMALIZATION
    # =========================================================

    @staticmethod
    def _normalize_text(value):
        """
        Normalize text before comparison.

        Example:

            "Mobile Phones"
            "mobile-phones"

        become comparable representations.
        """

        if value is None:
            return ""

        value = str(value).lower().strip()

        # Replace punctuation with spaces.
        value = re.sub(
            r"[^a-z0-9]+",
            " ",
            value,
        )

        # Remove duplicate spaces.
        value = re.sub(
            r"\s+",
            " ",
            value,
        )

        return value.strip()

    # =========================================================
    # TEXT SIMILARITY
    # =========================================================

    def _text_similarity(self, value_a, value_b):
        """
        Calculate simple token-based Jaccard similarity.

        Example:

            "smart phone"
            "smartphone"

        will not necessarily be identical, while:

            "wireless gaming mouse"
            "wireless mouse"

        will have meaningful overlap.

        Returns:
            float between 0.0 and 1.0
        """

        text_a = self._normalize_text(value_a)
        text_b = self._normalize_text(value_b)

        if not text_a or not text_b:
            return 0.0

        tokens_a = set(text_a.split())
        tokens_b = set(text_b.split())

        if not tokens_a or not tokens_b:
            return 0.0

        intersection = tokens_a.intersection(
            tokens_b
        )

        union = tokens_a.union(
            tokens_b
        )

        if not union:
            return 0.0

        return len(intersection) / len(union)

    # =========================================================
    # CATEGORICAL SIMILARITY
    # =========================================================

    def _categorical_similarity(
        self,
        value_a,
        value_b,
    ):
        """
        Exact normalized categorical comparison.

        Same value:
            1.0

        Different values:
            0.0

        Missing values:
            0.0
        """

        value_a = self._normalize_text(value_a)
        value_b = self._normalize_text(value_b)

        if not value_a or not value_b:
            return 0.0

        if value_a == value_b:
            return 1.0

        return 0.0

    # =========================================================
    # PRICE SIMILARITY
    # =========================================================

    @staticmethod
    def _price_similarity(
        price_a,
        price_b,
    ):
        """
        Calculate price similarity.

        The score is based on the relative difference between
        the two prices.

        Formula:

            1 - |price_a - price_b| / max(price_a, price_b)

        Example:

            price A = 1000
            price B = 1000

            similarity = 1.0

            price A = 1000
            price B = 500

            similarity = 0.5

        Returns:
            float between 0.0 and 1.0
        """

        try:
            price_a = float(price_a)
            price_b = float(price_b)

        except (TypeError, ValueError):
            return 0.0

        if price_a <= 0 or price_b <= 0:
            return 0.0

        maximum_price = max(
            price_a,
            price_b,
        )

        difference = abs(
            price_a - price_b
        )

        similarity = (
            1.0
            - difference / maximum_price
        )

        return max(
            0.0,
            min(
                1.0,
                similarity,
            ),
        )

    # =========================================================
    # PRODUCT SIMILARITY
    # =========================================================

    def _calculate_similarity(
        self,
        current_product,
        candidate_product,
    ):
        """
        Calculate weighted similarity between two products.

        Returns:
            float between 0.0 and 1.0
        """

        category_similarity = (
            self._categorical_similarity(
                current_product["category"],
                candidate_product["category"],
            )
        )

        subcategory_similarity = (
            self._categorical_similarity(
                current_product["subcategory"],
                candidate_product["subcategory"],
            )
        )

        brand_similarity = (
            self._categorical_similarity(
                current_product["brand"],
                candidate_product["brand"],
            )
        )

        description_similarity = (
            self._text_similarity(
                current_product["description"],
                candidate_product["description"],
            )
        )

        gender_similarity = (
            self._categorical_similarity(
                current_product["gender"],
                candidate_product["gender"],
            )
        )

        color_similarity = (
            self._categorical_similarity(
                current_product["color"],
                candidate_product["color"],
            )
        )

        size_similarity = (
            self._categorical_similarity(
                current_product["size"],
                candidate_product["size"],
            )
        )

        material_similarity = (
            self._categorical_similarity(
                current_product["material"],
                candidate_product["material"],
            )
        )

        price_similarity = (
            self._price_similarity(
                current_product["price"],
                candidate_product["price"],
            )
        )

        score = (
            self.CATEGORY_WEIGHT
            * category_similarity
            +
            self.SUBCATEGORY_WEIGHT
            * subcategory_similarity
            +
            self.BRAND_WEIGHT
            * brand_similarity
            +
            self.DESCRIPTION_WEIGHT
            * description_similarity
            +
            self.GENDER_WEIGHT
            * gender_similarity
            +
            self.COLOR_WEIGHT
            * color_similarity
            +
            self.SIZE_WEIGHT
            * size_similarity
            +
            self.MATERIAL_WEIGHT
            * material_similarity
            +
            self.PRICE_WEIGHT
            * price_similarity
        )

        return max(
            0.0,
            min(
                1.0,
                score,
            ),
        )

    # =========================================================
    # RECOMMEND
    # =========================================================

    def recommend(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ):
        """
        Generate content-based recommendations.

        Only products belonging to the requested tenant
        are considered.

        The current product is excluded.

        Inactive products are excluded.

        Args:
            tenant_id: Tenant requesting recommendations.
            product_id: Product currently being viewed.
            limit: Maximum number of recommendations.

        Returns:
            list[Recommendation]
        """

        if limit <= 0:
            return []

        # -----------------------------------------------------
        # FIND CURRENT PRODUCT
        # -----------------------------------------------------

        current_product_rows = self.products[
            (
                self.products["tenant_id"]
                == tenant_id
            )
            &
            (
                self.products["product_id"]
                == product_id
            )
        ]

        if current_product_rows.empty:
            raise ValueError(
                f"Product '{product_id}' does not belong "
                f"to tenant '{tenant_id}'."
            )

        current_product = (
            current_product_rows.iloc[0]
        )

        # -----------------------------------------------------
        # ONLY ACTIVE PRODUCTS
        # -----------------------------------------------------

        active_products = self.products[
            self.products["is_active"]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        ].copy()

        # -----------------------------------------------------
        # TENANT ISOLATION
        # -----------------------------------------------------

        candidate_products = active_products[
            active_products["tenant_id"]
            == tenant_id
        ].copy()

        # -----------------------------------------------------
        # EXCLUDE CURRENT PRODUCT
        # -----------------------------------------------------

        candidate_products = candidate_products[
            candidate_products["product_id"]
            != product_id
        ]

        if candidate_products.empty:
            return []

        # -----------------------------------------------------
        # CALCULATE SIMILARITY
        # -----------------------------------------------------

        recommendation_rows = []

        for _, candidate_product in (
            candidate_products.iterrows()
        ):

            score = self._calculate_similarity(
                current_product,
                candidate_product,
            )

            recommendation_rows.append(
                {
                    "product_id": candidate_product[
                        "product_id"
                    ],
                    "score": score,
                }
            )

        # -----------------------------------------------------
        # SORT BY SIMILARITY
        # -----------------------------------------------------

        recommendation_rows.sort(
            key=lambda row: (
                -row["score"],
                str(row["product_id"]),
            )
        )

        # -----------------------------------------------------
        # TAKE TOP N
        # -----------------------------------------------------

        recommendation_rows = (
            recommendation_rows[:limit]
        )

        # -----------------------------------------------------
        # CONVERT TO RECOMMENDATION OBJECTS
        # -----------------------------------------------------

        recommendations = []

        for row in recommendation_rows:

            recommendations.append(
                Recommendation(
                    product_id=str(
                        row["product_id"]
                    ),
                    score=round(
                        float(row["score"]),
                        4,
                    ),
                    reason="Similar product attributes",
                )
            )

        return recommendations