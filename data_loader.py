import pandas as pd

from config import (
    TENANTS_FILE,
    BRANCHES_FILE,
    CUSTOMERS_FILE,
    PRODUCTS_FILE,
    ORDERS_FILE,
    ORDER_ITEMS_FILE,
)


class DataLoader:
    """
    Responsible only for loading the recommendation engine datasets.

    This class does not contain recommendation logic.
    """

    def __init__(self):
        self.tenants = None
        self.branches = None
        self.customers = None
        self.products = None
        self.orders = None
        self.order_items = None

    def load(self):
        """
        Load all CSV files into pandas DataFrames.

        Returns:
            DataLoader: The current DataLoader instance.
        """

        self.tenants = pd.read_csv(TENANTS_FILE)
        self.branches = pd.read_csv(BRANCHES_FILE)
        self.customers = pd.read_csv(CUSTOMERS_FILE)
        self.products = pd.read_csv(PRODUCTS_FILE)
        self.orders = pd.read_csv(ORDERS_FILE)
        self.order_items = pd.read_csv(ORDER_ITEMS_FILE)

        return self

    def get_tenants(self):
        return self.tenants

    def get_branches(self):
        return self.branches

    def get_customers(self):
        return self.customers

    def get_products(self):
        return self.products

    def get_orders(self):
        return self.orders

    def get_order_items(self):
        return self.order_items