from data_loader import DataLoader
from engine.algorithms.popularity import PopularityAlgorithm


def create_algorithm():
    data = DataLoader().load()

    return PopularityAlgorithm(
        products=data.get_products(),
        orders=data.get_orders(),
        order_items=data.get_order_items(),
    )


def test_popularity_returns_recommendations():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_id
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=5,
    )

    assert len(recommendations) <= 5


def test_requested_product_is_not_recommended():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_id
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=5,
    )

    recommended_ids = {
        recommendation.product_id
        for recommendation in recommendations
    }

    assert product_id not in recommended_ids


def test_recommendation_limit_is_respected():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_id
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=3,
    )

    assert len(recommendations) <= 3


def test_zero_limit_returns_empty_list():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_id
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=0,
    )

    assert recommendations == []


def test_recommendations_belong_to_same_tenant():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_id
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=10,
    )

    recommended_ids = {
        recommendation.product_id
        for recommendation in recommendations
    }

    recommended_products = data.get_products()[
        data.get_products()["product_id"].isin(
            recommended_ids
        )
    ]

    assert all(
        recommended_products["tenant_id"] == tenant_id
    )


def test_recommendations_are_active_products():
    algorithm = create_algorithm()

    data = DataLoader().load()

    tenant_id = data.get_tenants().iloc[0]["tenant_id"]

    tenant_products = data.get_products()[
        (
            data.get_products()["tenant_id"] == tenant_id
        )
        &
        (
            data.get_products()["is_active"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        )
    ]

    product_id = tenant_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_id,
        product_id=product_id,
        limit=10,
    )

    recommended_ids = {
        recommendation.product_id
        for recommendation in recommendations
    }

    recommended_products = data.get_products()[
        data.get_products()["product_id"].isin(
            recommended_ids
        )
    ]

    assert all(
        recommended_products["is_active"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )