from data_loader import DataLoader
from engine import RecommendationEngine
from engine.algorithms.popularity import PopularityAlgorithm


def main():
    # ---------------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------------

    data = DataLoader().load()

    # ---------------------------------------------------------
    # CREATE POPULARITY ALGORITHM
    # ---------------------------------------------------------

    popularity_algorithm = PopularityAlgorithm(
        products=data.get_products(),
        orders=data.get_orders(),
        order_items=data.get_order_items(),
    )

    # ---------------------------------------------------------
    # CREATE RECOMMENDATION ENGINE
    # ---------------------------------------------------------

    engine = RecommendationEngine(
        algorithm=popularity_algorithm
    )

    # ---------------------------------------------------------
    # GET TENANT ID FROM USER
    # ---------------------------------------------------------

    tenant_id = input("Enter Tenant ID: ").strip()

    # ---------------------------------------------------------
    # GET PRODUCT ID FROM USER
    # ---------------------------------------------------------

    product_id = input("Enter Product ID: ").strip()

    # ---------------------------------------------------------
    # LOAD PRODUCTS
    # ---------------------------------------------------------

    products = data.get_products()

    # ---------------------------------------------------------
    # VALIDATE TENANT
    # ---------------------------------------------------------

    tenant = data.get_tenants()[
        data.get_tenants()["tenant_id"] == tenant_id
    ]

    if tenant.empty:
        raise ValueError(
            f"Tenant ID '{tenant_id}' does not exist."
        )

    # ---------------------------------------------------------
    # VALIDATE PRODUCT
    # ---------------------------------------------------------

    product = products[
        products["product_id"] == product_id
    ]

    if product.empty:
        raise ValueError(
            f"Product ID '{product_id}' does not exist."
        )

    # ---------------------------------------------------------
    # VALIDATE PRODUCT BELONGS TO TENANT
    # ---------------------------------------------------------

    product_tenant_id = product.iloc[0]["tenant_id"]

    if product_tenant_id != tenant_id:
        raise ValueError(
            f"Product '{product_id}' does not belong "
            f"to tenant '{tenant_id}'."
        )

    # ---------------------------------------------------------
    # CHECK PRODUCT IS ACTIVE
    # ---------------------------------------------------------

    is_active = (
        str(product.iloc[0]["is_active"])
        .lower()
        in ["true", "1", "yes"]
    )

    if not is_active:
        raise ValueError(
            f"Product '{product_id}' is inactive."
        )

    # ---------------------------------------------------------
    # FIND CURRENT PRODUCT DETAILS
    # ---------------------------------------------------------

    current_product = product.iloc[0]

    # ---------------------------------------------------------
    # GENERATE 5 RECOMMENDATIONS
    # ---------------------------------------------------------

    recommendations = engine.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=5,
    )

    # ---------------------------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("RECOMMENDATION ENGINE")
    print("=" * 70)

    print(f"Tenant ID : {tenant_id}")

    print()
    print("Current Product")
    print("-" * 70)

    print(
        f"Product ID : "
        f"{current_product['product_id']}"
    )

    print(
        f"Name       : "
        f"{current_product['name']}"
    )

    print(
        f"Category   : "
        f"{current_product['category']}"
    )

    print(
        f"Subcategory: "
        f"{current_product['subcategory']}"
    )

    print(
        f"Price      : "
        f"₹{float(current_product['price']):.2f}"
    )

    print()
    print("Recommendations")
    print("-" * 70)

    if not recommendations:
        print("No recommendations available.")

    else:

        for index, recommendation in enumerate(
            recommendations,
            start=1,
        ):

            recommended_product = products[
                products["product_id"]
                == recommendation.product_id
            ]

            if recommended_product.empty:
                continue

            recommended_product = (
                recommended_product.iloc[0]
            )

            print(
                f"{index}. "
                f"{recommended_product['name']}"
            )

            print(
                f"   Product ID : "
                f"{recommended_product['product_id']}"
            )

            print(
                f"   Category   : "
                f"{recommended_product['category']}"
            )

            print(
                f"   Subcategory: "
                f"{recommended_product['subcategory']}"
            )

            print(
                f"   Price      : "
                f"₹{float(recommended_product['price']):.2f}"
            )

            print(
                f"   Score      : "
                f"{recommendation.score:.4f}"
            )

            print(
                f"   Reason     : "
                f"{recommendation.reason}"
            )

            print()

    print("=" * 70)


if __name__ == "__main__":
    main()