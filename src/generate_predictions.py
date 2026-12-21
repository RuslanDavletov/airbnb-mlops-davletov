"""Подготовка результатов инференса для Streamlit."""

import pickle
from pathlib import Path

import pandas as pd
import numpy as np

from src.data import read_data
from src.train import split_data


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "artifacts/model.pkl"
LOCAL_PATH = ROOT / "data/listings.csv"
OUTPUT_DIR = ROOT / "examples/predictions"


def main():

    # Загрузка данных
    if LOCAL_PATH.exists():
        df = read_data(local_path=LOCAL_PATH)
        print("Источник данных: Local CSV")
    else:
        df = read_data()
        print("Источник данных: S3")

    # Очистка данных
    df = df.drop_duplicates().reset_index(drop=True)

    # Разделение на выборки
    _, X_val, X_test, _, _, _ = split_data(df)

    # Загрузка обученного Pipeline
    with MODEL_PATH.open("rb") as file:
        pipeline = pickle.load(file)

    print("Модель:", type(pipeline).__name__)

    # Получение прогнозов
    datasets = {
        "reference": X_val,
        "current": X_test
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, X in datasets.items():

        predictions = pipeline.predict(X)

        if not np.isfinite(predictions).all():
            raise ValueError("Некорректные прогнозы")

        result = pd.DataFrame({
            "predicted_price": predictions
        })

        output_path = OUTPUT_DIR / f"{name}.csv"

        result.to_csv(output_path, index=False)

        print(f"\nВыборка: {name}")
        print(f"Количество прогнозов: {len(result)}")
        print(f"Средний прогноз: {predictions.mean():.2f}")
        print(f"Файл: {output_path}")


if __name__ == "__main__":
    main()