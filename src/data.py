"""Чтение данных из S3 и локального CSV."""

import os
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATH = ROOT / "data/listings.csv"

def read_local_csv(path=LOCAL_PATH):
    """Чтение локального CSV-файла."""

    return pd.read_csv(
        path,
        dtype={"listing_id": str}
    )


def read_data(local_path=None):
    """Чтение из S3 или явно указанного локального файла."""

    if local_path is not None:
        return read_local_csv(local_path)

    load_dotenv(ROOT / ".env")

    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")

    if not bucket or not key:
        raise ValueError("Укажите S3_BUCKET и S3_KEY в .env")

    client = boto3.client(
        "s3",
        aws_access_key_id=os.getenv("KEY_ID"),
        aws_secret_access_key=os.getenv("ACCESS_KEY"),
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("S3_REGION") or None
    )

    response = client.get_object(
        Bucket=bucket,
        Key=key
    )

    with response["Body"] as body:
        return pd.read_csv(
            body,
            dtype={"listing_id": str}
        )