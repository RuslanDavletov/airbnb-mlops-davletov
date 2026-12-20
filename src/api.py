"""API для прогнозирования стоимости аренды Airbnb."""

import os
import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.train import FEATURES


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv("MODEL_PATH") or ROOT / "artifacts" / "model.pkl"
)


class PropertyInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: int = Field(ge=1)

    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    predicted_price: FiniteFloat


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(
    title="Airbnb Price API",
    version="1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(property_data: PropertyInput):
    df = pd.DataFrame(
        [property_data.model_dump()],
        columns=FEATURES
    )

    prediction = app.state.pipeline.predict(df)[0]

    return PredictionOutput(
        predicted_price=float(prediction)
    )