from collections import defaultdict
from itertools import combinations

import pandas as pd

from engine.algorithms import RecommendationAlgorithm
from engine.models import Recommendation


class FrequentlyBoughtTogetherAlgorithm(
    RecommendationAlgorithm
):
    """
    Frequently Bought Together (FBT) recommendation algorithm.

    Finds products that are frequently purchased together
    within the same order.

    Tenant isolation is strictly enforced.

    Example:

        Order 1:
            Product A
            Product B
            Product C

        Order 2:
            Product A
            Product B

        Result for Product A:

            Product B -> 2 orders
            Product C -> 1 order
    """

    def __init__(
        self,
        products: pd.DataFrame,
        orders: pd.DataFrame,
        order_items: pd.DataFrame,
    ):
        """
        Initialize the FBT algorithm.

        Args:
            products:
                Products dataframe.

            orders:
                Orders dataframe.

            order_items:
                Order items dataframe.
        """

        self.products = products.copy()
        self.orders = orders.copy()
        self.order_items = order_items.copy()

        self._validate_columns()

        self._prepare_data()

        # -----------------------------------------------------
        # Build co-occurrence statistics once.
        # -----------------------------------------------------

        self._co_occurrence = (
            self._build_co_occurrence()
        )

    # =========================================================
    # VALIDATION
    # =========================================================

    def _validate_columns(self):
        """
        Validate required columns.
        """

        required_product_columns = {
            "product_id",
            "tenant_id",
            "is_active",
        }

        required_order_columns = {
            "order_id",
            "tenant_id",
            "payment_status",
            "order_status",
        }

        required_order_item_columns = {
            "order_item_id",
            "tenant_id",
            "order_id",
            "product_id",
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

    # =========================================================
    # DATA PREPARATION
    # =========================================================

    def _prepare_data(self):
        """
        Normalize important columns.
        """

        self.products["is_active"] = (
            self.products["is_active"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        self.orders["payment_status"] = (
            self.orders["payment_status"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        self.orders["order_status"] = (
            self.orders["order_status"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        self.order_items["order_id"] = (
            self.order_items["order_id"]
            .astype(str)
            .str.strip()
        )

        self.order_items["product_id"] = (
            self.order_items["product_id"]
            .astype(str)
            .str.strip()
        )

        self.order_items["tenant_id"] = (
            self.order_items["tenant_id"]
            .astype(str)
            .str.strip()
        )

        self.orders["order_id"] = (
            self.orders["order_id"]
            .astype(str)
            .str.strip()
        )

        self.orders["tenant_id"] = (
            self.orders["tenant_id"]
            .astype(str)
            .str.strip()
        )

        self.products["product_id"] = (
            self.products["product_id"]
            .astype(str)
            .str.strip()
        )

        self.products["tenant_id"] = (
            self.products["tenant_id"]
            .astype(str)
            .str.strip()
        )

    # =========================================================
    # VALID ORDER
    # =========================================================

    @staticmethod
    def _is_valid_order(row):
        """
        Determine whether an order should be used for FBT.

        We only use successfully paid and completed orders.

        This prevents cancelled/failed orders from influencing
        purchase relationships.
        """

        payment_status = str(
            row["payment_status"]
        ).strip().upper()

        order_status = str(
            row["order_status"]
        ).strip().upper()

        valid_payment_statuses = {
            "PAID",
            "SUCCESS",
            "COMPLETED",
        }

        valid_order_statuses = {
            "COMPLETED",
            "DELIVERED",
        }

        return (
            payment_status
            in valid_payment_statuses
            and
            order_status
            in valid_order_statuses
        )

    # =========================================================
    # BUILD CO-OCCURRENCE
    # =========================================================

    def _build_co_occurrence(self):
        """
        Build product co-occurrence statistics.

        Structure:

            {
                tenant_id: {
                    product_a: {
                        product_b: count,
                        product_c: count,
                    }
                }
            }

        The count represents the number of valid orders
        where both products appeared.
        """

        co_occurrence = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(int)
            )
        )

        # -----------------------------------------------------
        # Keep only valid orders.
        # -----------------------------------------------------

        valid_orders = self.orders[
            self.orders.apply(
                self._is_valid_order,
                axis=1,
            )
        ]

        if valid_orders.empty:
            return co_occurrence

        valid_order_ids = set(
            valid_orders["order_id"]
        )

        # -----------------------------------------------------
        # Keep only order items belonging to valid orders.
        # -----------------------------------------------------

        valid_items = self.order_items[
            self.order_items["order_id"].isin(
                valid_order_ids
            )
        ].copy()

        if valid_items.empty:
            return co_occurrence

        # -----------------------------------------------------
        # Keep only active products.
        # -----------------------------------------------------

        active_products = self.products[
            self.products["is_active"].isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        ]

        active_product_ids = set(
            active_products["product_id"]
        )

        valid_items = valid_items[
            valid_items["product_id"].isin(
                active_product_ids
            )
        ]

        if valid_items.empty:
            return co_occurrence

        # -----------------------------------------------------
        # Group products by tenant + order.
        # -----------------------------------------------------

        grouped_orders = (
            valid_items
            .groupby(
                [
                    "tenant_id",
                    "order_id",
                ]
            )["product_id"]
            .apply(
                lambda products: sorted(
                    set(products)
                )
            )
        )

        # -----------------------------------------------------
        # Generate product pairs.
        # -----------------------------------------------------

        for (
            tenant_id,
            order_id,
        ), product_ids in grouped_orders.items():

            # An order with one product cannot create
            # a frequently-bought-together relationship.

            if len(product_ids) < 2:
                continue

            # Create every unique pair once.

            for product_a, product_b in combinations(
                product_ids,
                2,
            ):

                # Tenant-specific co-occurrence.

                co_occurrence[
                    tenant_id
                ][product_a][product_b] += 1

                co_occurrence[
                    tenant_id
                ][product_b][product_a] += 1

        return co_occurrence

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
        Generate Frequently Bought Together recommendations.

        Args:
            tenant_id:
                Tenant requesting recommendations.

            product_id:
                Current product.

            limit:
                Maximum number of recommendations.

        Returns:
            list[Recommendation]
        """

        if limit <= 0:
            return []

        tenant_id = str(
            tenant_id
        ).strip()

        product_id = str(
            product_id
        ).strip()

        # -----------------------------------------------------
        # Verify product belongs to tenant.
        # -----------------------------------------------------

        current_product = self.products[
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

        if current_product.empty:
            raise ValueError(
                f"Product '{product_id}' does not belong "
                f"to tenant '{tenant_id}'."
            )

        # -----------------------------------------------------
        # Get relationships for this tenant/product.
        # -----------------------------------------------------

        tenant_relationships = (
            self._co_occurrence.get(
                tenant_id,
                {}
            )
        )

        product_relationships = (
            tenant_relationships.get(
                product_id,
                {}
            )
        )

        if not product_relationships:
            return []

        # -----------------------------------------------------
        # Find maximum co-occurrence.
        # -----------------------------------------------------

        max_count = max(
            product_relationships.values()
        )

        if max_count <= 0:
            return []

        # -----------------------------------------------------
        # Create ranked recommendations.
        # -----------------------------------------------------

        ranked_products = []

        for (
            candidate_product_id,
            count,
        ) in product_relationships.items():

            score = (
                count / max_count
            )

            ranked_products.append(
                {
                    "product_id": candidate_product_id,
                    "count": count,
                    "score": score,
                }
            )

        # -----------------------------------------------------
        # Sort:
        #
        # 1. Highest co-occurrence
        # 2. Product ID for deterministic ordering
        # -----------------------------------------------------

        ranked_products.sort(
            key=lambda row: (
                -row["count"],
                str(row["product_id"]),
            )
        )

        # -----------------------------------------------------
        # Take top N.
        # -----------------------------------------------------

        ranked_products = ranked_products[
            :limit
        ]

        # -----------------------------------------------------
        # Convert to Recommendation objects.
        # -----------------------------------------------------

        recommendations = []

        for row in ranked_products:

            recommendations.append(
                Recommendation(
                    product_id=str(
                        row["product_id"]
                    ),
                    score=round(
                        float(row["score"]),
                        4,
                    ),
                    reason=(
                        "Frequently bought together "
                        f"({row['count']} orders)"
                    ),
                )
            )

        return recommendations