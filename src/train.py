"""Подготовка данных, обучение и оценка модели Airbnb."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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
    """Разделение данных на обучающую и тестовую выборки."""

    missing = set(FEATURES + [TARGET]) - set(df.columns)

    if missing:
        raise ValueError(
            f"Отсутствуют колонки: {sorted(missing)}"
        )

    X = df[FEATURES].copy()
    y = pd.to_numeric(df[TARGET], errors="raise")

    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError(
            "Целевая переменная должна содержать "
            "конечные положительные цены"
        )

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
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