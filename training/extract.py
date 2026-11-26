from pathlib import Path
from typing import Dict
import pandas as pd
import logging
from sqlalchemy import text
from core.config import settings
from core.database import engine

logger = logging.getLogger(__name__)


class DataExtractor:
    """
    Extracts required data from PostgreSQL/SQLite database or CSV files.
    Ensures VendoKit PostgreSQL remains the single source of truth.
    """

    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or settings.DATA_DIR

    def extract_from_db(self) -> Dict[str, pd.DataFrame]:
        """Attempt to extract datasets from database tables."""
        tables = ["tenants", "branches", "customers", "products", "orders", "order_items"]
        data = {}
        with engine.connect() as conn:
            for tbl in tables:
                data[tbl] = pd.read_sql(f"SELECT * FROM {tbl}", conn)
        return data

    def extract_from_csv(self) -> Dict[str, pd.DataFrame]:
        """Fallback to load datasets directly from CSV directory."""
        files = {
            "tenants": self.data_dir / "tenants.csv",
            "branches": self.data_dir / "branches.csv",
            "customers": self.data_dir / "customers.csv",
            "products": self.data_dir / "products.csv",
            "orders": self.data_dir / "orders.csv",
            "order_items": self.data_dir / "order_items.csv",
        }
        data = {}
        for name, filepath in files.items():
            if not filepath.exists():
                raise FileNotFoundError(f"Missing required dataset: {filepath}")
            data[name] = pd.read_csv(filepath)
        return data

    def extract(self, prefer_csv: bool = True) -> Dict[str, pd.DataFrame]:
        """Extract training datasets, preferring CSV files from data_dir when available."""
        if prefer_csv and (self.data_dir / "tenants.csv").exists():
            csv_data = self.extract_from_csv()
            logger.info(f"Successfully loaded training data from CSV directory: {self.data_dir}")
            return csv_data

        try:
            db_data = self.extract_from_db()
            if not db_data["tenants"].empty and not db_data["products"].empty:
                logger.info("Successfully extracted training data from database.")
                return db_data
        except Exception as e:
            logger.info(f"Database extract unavailable ({e}); falling back to CSV datasets.")

        csv_data = self.extract_from_csv()
        logger.info(f"Successfully loaded training data from CSV files: {self.data_dir}")
        return csv_data
