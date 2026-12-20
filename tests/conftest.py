import pandas as pd
import pytest

from src.train import split_data, build_pipeline


@pytest.fixture
def sample_data():
    """Небольшой тестовый набор данных Airbnb."""

    return pd.DataFrame({
        "listing_id": ["001", "002", "003", "004",
                       "005", "006", "007", "008"],
        "snapshot_date": (
            ["2026-03-21"] * 4
            + ["2026-06-19"] * 2
            + ["2026-09-17"] * 2
        ),
        "latitude": [51.50, 51.51, 51.52, 51.53,
                     51.54, 51.55, 51.56, 51.57],
        "longitude": [-0.10, -0.11, -0.12, -0.13,
                      -0.14, -0.15, -0.16, -0.17],
        "accommodates": [2, 4, 6, 2, 2, 4, 2, 6],
        "bathrooms": [1, 1, 2, None, 1, 2, 1, 2],
        "bedrooms": [1, 2, 3, 1, 1, 2, 1, 3],
        "beds": [1, 2, 3, 1, 1, 2, 1, 3],
        "minimum_nights": [1, 2, 3, 1, 2, 3, 1, 2],
        "neighbourhood_cleansed": [
            "Camden", "Westminster", "Camden", "Southwark",
            "Camden", "Westminster", "Greenwich", "Camden"
        ],
        "property_type": [
            "Private room in rental unit",
            "Entire rental unit",
            "Entire rental unit",
            "Private room in rental unit",
            "Entire rental unit",
            "Entire rental unit",
            "Entire condo",
            "Entire rental unit"
        ],
        "room_type": [
            "Private room", "Entire home/apt",
            "Entire home/apt", "Private room",
            "Entire home/apt", "Entire home/apt",
            "Entire home/apt", "Entire home/apt"
        ],
        "price": [90, 160, 240, 110, 140, 200, 135, 260]
    })


@pytest.fixture
def split_samples(sample_data):
    """Разделение тестового набора по времени."""

    return split_data(sample_data)


@pytest.fixture
def trained_pipeline(split_samples):
    """Обученный Pipeline для быстрых тестов."""

    X_train, _, _, y_train, _, _ = split_samples

    pipeline = build_pipeline()

    pipeline.set_params(
        model__n_estimators=5,
        model__min_samples_leaf=1,
        model__n_jobs=1
    )

    pipeline.fit(X_train, y_train)

    return pipeline