import pandas as pd

from engine.algorithms import RecommendationAlgorithm
from engine.models import Recommendation


class PopularityAlgorithm(RecommendationAlgorithm):
    """
    Popularity-based recommendation algorithm.

    Popularity is calculated separately for every tenant.

    Signals:

        1. Unique customers purchasing the product
        2. Number of orders containing the product
        3. Total quantity purchased

    Score:

        40% customer adoption
        35% order frequency
        25% quantity sold
    """

    CUSTOMER_WEIGHT = 0.40
    ORDER_WEIGHT = 0.35
    QUANTITY_WEIGHT = 0.25

    def __init__(
        self,
        products: pd.DataFrame,
        orders: pd.DataFrame,
        order_items: pd.DataFrame,
    ):
        self.products = products.copy()
        self.orders = orders.copy()
        self.order_items = order_items.copy()

        self._validate_columns()

        # Build popularity statistics once during initialization.
        self._popularity = self._build_popularity()

    def _validate_columns(self):
        """
        Validate that all columns required by this algorithm exist.
        """

        required_product_columns = {
            "product_id",
            "tenant_id",
            "is_active",
        }

        required_order_columns = {
            "order_id",
            "tenant_id",
            "customer_id",
            "payment_status",
            "order_status",
        }

        required_order_item_columns = {
            "order_item_id",
            "tenant_id",
            "order_id",
            "product_id",
            "quantity",
        }

        missing_product_columns = (
            required_product_columns
            - set(self.products.columns)
        )

        missing_order_columns = (
            required_order_columns
            - set(self.orders.columns)
        )

        missing_order_item_columns = (
            required_order_item_columns
            - set(self.order_items.columns)
        )

        if missing_product_columns:
            raise ValueError(
                "Missing columns in products.csv: "
                f"{sorted(missing_product_columns)}"
            )

        if missing_order_columns:
            raise ValueError(
                "Missing columns in orders.csv: "
                f"{sorted(missing_order_columns)}"
            )

        if missing_order_item_columns:
            raise ValueError(
                "Missing columns in order_items.csv: "
                f"{sorted(missing_order_item_columns)}"
            )

    @staticmethod
    def _normalize_within_tenant(
        dataframe: pd.DataFrame,
        column: str,
    ) -> pd.Series:
        """
        Normalize a metric relative to the maximum value
        within each tenant.

        Example:

            Tenant A
                Product 1 -> 100
                Product 2 -> 50

            becomes:

                Product 1 -> 1.0
                Product 2 -> 0.5
        """

        maximum_values = dataframe.groupby(
            "tenant_id"
        )[column].transform("max")

        normalized = dataframe[column].div(
            maximum_values.replace(0, 1)
        )

        return normalized.fillna(0.0)

    def _build_popularity(self) -> pd.DataFrame:
        """
        Build tenant-specific popularity statistics.

        Only PAID + COMPLETED orders are considered valid purchases.
        """

        # Only count actual completed and paid purchases.
        valid_orders = self.orders[
            (
                self.orders["payment_status"]
                .astype(str)
                .str.upper()
                == "PAID"
            )
            &
            (
                self.orders["order_status"]
                .astype(str)
                .str.upper()
                == "COMPLETED"
            )
        ].copy()

        # Keep only fields required for the popularity calculation.
        valid_orders = valid_orders[
            [
                "order_id",
                "tenant_id",
                "customer_id",
            ]
        ]

        # Join order items with valid orders.
        #
        # tenant_id is deliberately included in the join.
        # This prevents an order item from one tenant from
        # accidentally matching an order belonging to another tenant.
        purchases = self.order_items.merge(
            valid_orders,
            on=[
                "order_id",
                "tenant_id",
            ],
            how="inner",
        )

        # Make sure quantity is numeric.
        purchases["quantity"] = pd.to_numeric(
            purchases["quantity"],
            errors="coerce",
        ).fillna(0)

        # Calculate the three raw popularity signals.
        popularity = (
            purchases
            .groupby(
                [
                    "tenant_id",
                    "product_id",
                ],
                as_index=False,
            )
            .agg(
                unique_customers=(
                    "customer_id",
                    "nunique",
                ),
                order_count=(
                    "order_id",
                    "nunique",
                ),
                quantity_sold=(
                    "quantity",
                    "sum",
                ),
            )
        )

        # Normalize every signal independently within each tenant.
        popularity["customer_score"] = (
            self._normalize_within_tenant(
                popularity,
                "unique_customers",
            )
        )

        popularity["order_score"] = (
            self._normalize_within_tenant(
                popularity,
                "order_count",
            )
        )

        popularity["quantity_score"] = (
            self._normalize_within_tenant(
                popularity,
                "quantity_sold",
            )
        )

        # Weighted popularity score.
        popularity["score"] = (
            self.CUSTOMER_WEIGHT
            * popularity["customer_score"]
            +
            self.ORDER_WEIGHT
            * popularity["order_score"]
            +
            self.QUANTITY_WEIGHT
            * popularity["quantity_score"]
        )

        return popularity

    def recommend(
        self,
        tenant_id: str,
        product_id: str,
        limit: int = 5,
    ):
        """
        Return the most popular products for a tenant.

        The requested product itself is excluded.

        Args:
            tenant_id: Tenant requesting recommendations.
            product_id: Current product.
            limit: Maximum number of recommendations.

        Returns:
            list[Recommendation]
        """

        if limit <= 0:
            return []

        # ---------------------------------------------------------
        # TENANT ISOLATION CHECK
        # ---------------------------------------------------------
        #
        # The requested product MUST belong to the requested tenant.
        #
        tenant_products = self.products[
            self.products["tenant_id"] == tenant_id
        ]

        requested_product = tenant_products[
            tenant_products["product_id"] == product_id
        ]

        if requested_product.empty:
            raise ValueError(
                f"Product '{product_id}' does not belong "
                f"to tenant '{tenant_id}'."
            )

        # ---------------------------------------------------------
        # ACTIVE PRODUCTS ONLY
        # ---------------------------------------------------------
        #
        # Do not recommend inactive products.
        #
        active_products = tenant_products[
            tenant_products["is_active"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        ]

        active_product_ids = set(
            active_products["product_id"]
        )

        # ---------------------------------------------------------
        # TENANT-SPECIFIC POPULARITY
        # ---------------------------------------------------------

        popularity = self._popularity[
            self._popularity["tenant_id"] == tenant_id
        ].copy()

        # Safety check.
        #
        # Even though the dataframe was already filtered by tenant_id,
        # we additionally restrict the products to the tenant's
        # active products.
        popularity = popularity[
            popularity["product_id"].isin(
                active_product_ids
            )
        ]

        # Never recommend the product currently being viewed.
        popularity = popularity[
            popularity["product_id"] != product_id
        ]

        # Highest popularity first.
        #
        # product_id is used as a deterministic tie-breaker.
        popularity = popularity.sort_values(
            by=[
                "score",
                "product_id",
            ],
            ascending=[
                False,
                True,
            ],
        )

        recommendations = popularity.head(limit)

        return [
            Recommendation(
                product_id=str(row["product_id"]),
                score=round(
                    float(row["score"]),
                    4,
                ),
                reason="Popular among customers",
            )
            for _, row in recommendations.iterrows()
        ]