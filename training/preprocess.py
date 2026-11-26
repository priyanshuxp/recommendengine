from typing import Dict, Tuple
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Validates, cleans, and standardizes datasets for recommendation training.
    Enforces tenant isolation and schema consistency.
    """

    def validate(self, data: Dict[str, pd.DataFrame]) -> bool:
        """Validate required columns and datasets."""
        required_tables = ["tenants", "products", "orders", "order_items"]
        for tbl in required_tables:
            if tbl not in data or data[tbl].empty:
                raise ValueError(f"Table '{tbl}' is missing or empty in extracted data.")

        # Check tenant_id exists across all tables
        for tbl in required_tables:
            if "tenant_id" not in data[tbl].columns:
                raise ValueError(f"Missing required 'tenant_id' column in '{tbl}'.")

        return True

    def preprocess(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Clean and transform data."""
        self.validate(data)

        # 1. Clean products
        products = data["products"].copy()
        products["is_active"] = (
            products["is_active"].astype(str).str.lower().isin(["true", "1", "yes"])
        )
        products["price"] = pd.to_numeric(products["price"], errors="coerce").fillna(0.0)
        for col in ["category", "subcategory", "brand", "description"]:
            if col in products.columns:
                products[col] = products[col].fillna("").astype(str)

        # 2. Clean orders
        orders = data["orders"].copy()
        if "order_date" in orders.columns:
            orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")

        # 3. Clean order items
        order_items = data["order_items"].copy()
        order_items["quantity"] = pd.to_numeric(order_items["quantity"], errors="coerce").fillna(1).astype(int)
        order_items["unit_price"] = pd.to_numeric(order_items.get("unit_price", 0.0), errors="coerce").fillna(0.0)

        # Ensure cross-table integrity: verify items belong to valid orders
        valid_order_ids = set(orders["order_id"])
        order_items = order_items[order_items["order_id"].isin(valid_order_ids)]

        data["products"] = products
        data["orders"] = orders
        data["order_items"] = order_items

        logger.info(
            f"Preprocessed successfully: {len(products)} products, "
            f"{len(orders)} orders, {len(order_items)} order items."
        )
        return data
