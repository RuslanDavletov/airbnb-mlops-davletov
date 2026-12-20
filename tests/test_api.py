import pickle

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src import api
from src.train import FEATURES


@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    monkeypatch.setattr(api, "MODEL_PATH", path)

    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    return {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "accommodates": 4,
        "bathrooms": 1,
        "bedrooms": 2,
        "beds": 2,
        "minimum_nights": 3,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict(client, valid_payload, trained_pipeline):
    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200

    result = response.json()

    assert "predicted_price" in result
    assert isinstance(result["predicted_price"], float)

    df = pd.DataFrame(
        [valid_payload],
        columns=FEATURES
    )

    expected = trained_pipeline.predict(df)[0]

    assert result["predicted_price"] == pytest.approx(expected)


def test_predict_missing_optional(client, valid_payload):
    valid_payload.pop("bathrooms")
    valid_payload.pop("bedrooms")
    valid_payload.pop("beds")

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


@pytest.mark.parametrize("field, value", [
    ("accommodates", 0),
    ("accommodates", "4"),
    ("latitude", 91),
    ("price", 200)
])
def test_invalid_predict(client, valid_payload, field, value):
    valid_payload[field] = value

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422


def test_missing_required_field(client, valid_payload):
    valid_payload.pop("room_type")

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 422