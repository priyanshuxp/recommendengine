import sys
from pathlib import Path
import pandas as pd
import logging

base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))

from core.database import engine, Base
from core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DatabaseSeeder")


def seed_database():
    logger.info(f"Seeding database at {settings.DATABASE_URL}...")
    Base.metadata.create_all(bind=engine)

    csv_mapping = {
        "tenants": settings.DATA_DIR / "tenants.csv",
        "branches": settings.DATA_DIR / "branches.csv",
        "customers": settings.DATA_DIR / "customers.csv",
        "products": settings.DATA_DIR / "products.csv",
        "orders": settings.DATA_DIR / "orders.csv",
        "order_items": settings.DATA_DIR / "order_items.csv",
    }

    with engine.begin() as conn:
        for table_name, csv_path in csv_mapping.items():
            if not csv_path.exists():
                logger.warning(f"File {csv_path} not found. Skipping.")
                continue

            df = pd.read_csv(csv_path)
            # Boolean conversions
            if "is_active" in df.columns:
                df["is_active"] = df["is_active"].astype(str).str.lower().isin(["true", "1", "yes"])

            logger.info(f"Writing {len(df)} records into table '{table_name}'...")
            df.to_sql(table_name, conn, if_exists="replace", index=False)

    logger.info("Database seeding completed successfully.")


if __name__ == "__main__":
    seed_database()
