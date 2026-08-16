from pathlib import Path


# Root directory of the recommendation engine project
BASE_DIR = Path(__file__).resolve().parent

# CSV data directory
DATA_DIR = BASE_DIR / "data"

# CSV files
TENANTS_FILE = DATA_DIR / "tenants.csv"
BRANCHES_FILE = DATA_DIR / "branches.csv"
CUSTOMERS_FILE = DATA_DIR / "customers.csv"
PRODUCTS_FILE = DATA_DIR / "products.csv"
ORDERS_FILE = DATA_DIR / "orders.csv"
ORDER_ITEMS_FILE = DATA_DIR / "order_items.csv"