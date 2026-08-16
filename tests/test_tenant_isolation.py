import pytest

from data_loader import DataLoader
from engine.algorithms.popularity import PopularityAlgorithm


def create_algorithm():
    data = DataLoader().load()

    return (
        data,
        PopularityAlgorithm(
            products=data.get_products(),
            orders=data.get_orders(),
            order_items=data.get_order_items(),
        ),
    )


def test_tenant_one_cannot_receive_tenant_two_products():
    data, algorithm = create_algorithm()

    tenants = data.get_tenants()

    assert len(tenants) >= 2, (
        "Tenant isolation test requires at least two tenants."
    )

    tenant_one = tenants.iloc[0]["tenant_id"]
    tenant_two = tenants.iloc[1]["tenant_id"]

    tenant_one_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_one
    ]

    tenant_two_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_two
    ]

    assert not tenant_one_products.empty
    assert not tenant_two_products.empty

    product_id = tenant_one_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_one,
        product_id=product_id,
        limit=100,
    )

    recommended_ids = {
        recommendation.product_id
        for recommendation in recommendations
    }

    tenant_two_product_ids = set(
        tenant_two_products["product_id"]
    )

    assert recommended_ids.isdisjoint(
        tenant_two_product_ids
    )


def test_tenant_two_cannot_receive_tenant_one_products():
    data, algorithm = create_algorithm()

    tenants = data.get_tenants()

    assert len(tenants) >= 2, (
        "Tenant isolation test requires at least two tenants."
    )

    tenant_one = tenants.iloc[0]["tenant_id"]
    tenant_two = tenants.iloc[1]["tenant_id"]

    tenant_one_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_one
    ]

    tenant_two_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_two
    ]

    assert not tenant_one_products.empty
    assert not tenant_two_products.empty

    product_id = tenant_two_products.iloc[0]["product_id"]

    recommendations = algorithm.recommend(
        tenant_id=tenant_two,
        product_id=product_id,
        limit=100,
    )

    recommended_ids = {
        recommendation.product_id
        for recommendation in recommendations
    }

    tenant_one_product_ids = set(
        tenant_one_products["product_id"]
    )

    assert recommended_ids.isdisjoint(
        tenant_one_product_ids
    )


def test_product_from_wrong_tenant_is_rejected():
    data, algorithm = create_algorithm()

    tenants = data.get_tenants()

    assert len(tenants) >= 2

    tenant_one = tenants.iloc[0]["tenant_id"]
    tenant_two = tenants.iloc[1]["tenant_id"]

    tenant_two_products = data.get_products()[
        data.get_products()["tenant_id"] == tenant_two
    ]

    product_from_tenant_two = (
        tenant_two_products.iloc[0]["product_id"]
    )

    with pytest.raises(ValueError):
        algorithm.recommend(
            tenant_id=tenant_one,
            product_id=product_from_tenant_two,
            limit=5,
        )


def test_all_recommendations_have_correct_tenant():
    data, algorithm = create_algorithm()

    for tenant_id in data.get_tenants()["tenant_id"]:

        tenant_products = data.get_products()[
            data.get_products()["tenant_id"] == tenant_id
        ]

        if tenant_products.empty:
            continue

        product_id = tenant_products.iloc[0]["product_id"]

        recommendations = algorithm.recommend(
            tenant_id=tenant_id,
            product_id=product_id,
            limit=100,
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