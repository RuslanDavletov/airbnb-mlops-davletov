from io import BytesIO
from unittest.mock import Mock

import pytest

from src import data
from src.train import FEATURES, split_data


def test_read_local_csv(tmp_path):
    path = tmp_path / "listings.csv"

    path.write_text(
        "listing_id,price\n001,100\n002,200\n",
        encoding="utf-8"
    )

    df = data.read_data(local_path=path)

    assert list(df.columns) == ["listing_id", "price"]
    assert len(df) == 2
    assert df["listing_id"].tolist() == ["001", "002"]
    assert df["price"].tolist() == [100, 200]


def test_read_s3(monkeypatch):
    mock_client = Mock()

    mock_client.get_object.return_value = {
        "Body": BytesIO(
            b"listing_id,price\n001,100\n002,200\n"
        )
    }

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "listings.csv")
    monkeypatch.setenv("KEY_ID", "test-key")
    monkeypatch.setenv("ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("S3_REGION", "us-east-1")

    monkeypatch.setattr(
        data,
        "load_dotenv",
        lambda *args, **kwargs: None
    )

    monkeypatch.setattr(
        data.boto3,
        "client",
        Mock(return_value=mock_client)
    )

    df = data.read_data()

    assert list(df.columns) == ["listing_id", "price"]
    assert len(df) == 2
    assert df["listing_id"].tolist() == ["001", "002"]
    assert df["price"].tolist() == [100, 200]

    mock_client.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="listings.csv"
    )


def test_split_data(split_samples):
    X_train, X_val, X_test, y_train, y_val, y_test = split_samples

    assert len(X_train) == 4
    assert len(X_val) == 2
    assert len(X_test) == 2

    assert X_train.index.tolist() == [0, 1, 2, 3]
    assert X_val.index.tolist() == [4, 5]
    assert X_test.index.tolist() == [6, 7]

    for X, y in [
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test)
    ]:
        assert list(X.columns) == FEATURES
        assert X.index.equals(y.index)
        assert "price" not in X.columns


def test_missing_feature(sample_data):
    df = sample_data.drop(columns=["bathrooms"])

    with pytest.raises(ValueError, match="Отсутствуют колонки"):
        split_data(df)