from pathlib import Path
from typing import Dict, Optional
import pandas as pd

from core.config import settings


class DataLoader:
    """
    Unified Data Loader for VendoKit datasets.
    Supports both synthetic multi-tenant test data and raw production/seed data.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else settings.DATA_DIR
        self.tenants: Optional[pd.DataFrame] = None
        self.branches: Optional[pd.DataFrame] = None
        self.customers: Optional[pd.DataFrame] = None
        self.products: Optional[pd.DataFrame] = None
        self.orders: Optional[pd.DataFrame] = None
        self.order_items: Optional[pd.DataFrame] = None

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Loads all core datasets into memory and returns dictionary of DataFrames."""
        self.tenants = self.load_csv("tenants.csv")
        self.branches = self.load_csv("branches.csv")
        self.customers = self.load_csv("customers.csv")
        self.products = self.load_csv("products.csv")
        self.orders = self.load_csv("orders.csv")
        self.order_items = self.load_csv("order_items.csv")

        return {
            "tenants": self.tenants,
            "branches": self.branches,
            "customers": self.customers,
            "products": self.products,
            "orders": self.orders,
            "order_items": self.order_items,
        }

    def load_csv(self, filename: str) -> pd.DataFrame:
        filepath = self.data_dir / filename
        if not filepath.exists():
            # Fallback to raw if not found in synthetic
            raw_fallback = settings.RAW_DATA_DIR / filename
            if raw_fallback.exists():
                return pd.read_csv(raw_fallback)
            return pd.DataFrame()
        return pd.read_csv(filepath)
