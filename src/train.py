"""Подготовка данных, обучение и оценка модели Airbnb."""

import numpy as np
import pandas as pd
import os
import pickle
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data import read_data

# Числовые признаки
NUMERIC = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]


# Категориальные признаки
CATEGORICAL = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]


# Все входные признаки и целевая переменная
FEATURES = NUMERIC + CATEGORICAL

TARGET = "price"


def split_data(df):
    """Разделение данных по датам выгрузки."""

    required = set(FEATURES + [TARGET, "snapshot_date"])
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Отсутствуют колонки: {sorted(missing)}"
        )

    dates = pd.to_datetime(
        df["snapshot_date"],
        errors="raise"
    ).dt.normalize()

    X = df[FEATURES].copy()
    y = pd.to_numeric(df[TARGET], errors="raise")

    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Обнаружены некорректные цены")

    train_mask = dates == "2026-03-21"
    val_mask = dates == "2026-06-19"
    test_mask = dates == "2026-09-17"

    if not (train_mask | val_mask | test_mask).all():
        raise ValueError("Обнаружены неожиданные даты выгрузки")

    if not all(mask.any() for mask in [
        train_mask, val_mask, test_mask
    ]):
        raise ValueError("Одна из выборок пуста")

    return (
        X.loc[train_mask],
        X.loc[val_mask],
        X.loc[test_mask],
        y.loc[train_mask],
        y.loc[val_mask],
        y.loc[test_mask]
    )


def build_preprocessor():
    """Создание предобработчика признаков."""

    numeric_transformer = SimpleImputer(
        strategy="median"
    )

    categorical_transformer = Pipeline([
        (
            "impute",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encode",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        ("num", numeric_transformer, NUMERIC),
        ("cat", categorical_transformer, CATEGORICAL)
    ])

def build_pipeline():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ))
    ])

def metrics(y_true, y_pred):
    """Расчёт метрик качества регрессии."""

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "R2": float(
            r2_score(y_true, y_pred)
        )
    }

def main():
    """Запуск полного процесса обучения модели."""

    df = read_data()
    print(f"Строк до очистки: {len(df)}")

    df = df.drop_duplicates().reset_index(drop=True)

    if df.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Повторные ID внутри снимка")

    print(f"Строк после очистки: {len(df)}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    pipeline = build_pipeline()

    print("Обучение модели...")
    pipeline.fit(X_train, y_train)

    print("Validation:", metrics(y_val, pipeline.predict(X_val)))
    print("Test:", metrics(y_test, pipeline.predict(X_test)))

    root = Path(__file__).resolve().parents[1]

    model_path = Path(
        os.getenv("MODEL_PATH") or root / "artifacts" / "model.pkl"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()