from __future__ import annotations

import geopandas as gpd
import pandas as pd
from fastapi import HTTPException
from shapely.geometry import Point
from xgboost import XGBClassifier

from backend.app.config import BOUNDARY_FILE, FEATURE_COLUMNS, LANDCOVER_CLASSES, MODEL_FEATURE_COLUMNS, MODEL_FILE
from backend.app.schemas import LandslideInput


model = XGBClassifier()
model.load_model(MODEL_FILE)

NER_BOUNDARY = gpd.read_file(BOUNDARY_FILE, layer="NER_boundary")


def validate_prediction_location(longitude: float, latitude: float) -> None:
    point = Point(longitude, latitude)
    if not NER_BOUNDARY.geometry.covers(point).any():
        raise HTTPException(
            status_code=400,
            detail="Location is outside the Northeast India study area.",
        )


def validate_landcover_class(landcover_class: int) -> None:
    if landcover_class not in LANDCOVER_CLASSES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported landcover_class. Expected one of: "
                + ", ".join(str(value) for value in LANDCOVER_CLASSES)
                + "."
            ),
        )


def classify_risk(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    if probability < 0.80:
        return "High"
    return "Very High"


def predict_landslide_risk(data: LandslideInput) -> dict:
    validate_prediction_location(data.longitude, data.latitude)
    validate_landcover_class(data.landcover_class)

    input_data = data.model_dump()
    df = pd.DataFrame([input_data])
    X = df[FEATURE_COLUMNS].copy()

    landcover_dummies = pd.get_dummies(
        df["landcover_class"],
        prefix="landcover_class",
        dtype=int,
    )
    landcover_dummies = landcover_dummies.reindex(
        columns=[f"landcover_class_{value}" for value in LANDCOVER_CLASSES],
        fill_value=0,
    )

    X = pd.concat([X, landcover_dummies], axis=1)
    X = X.reindex(columns=MODEL_FEATURE_COLUMNS)

    probability = float(model.predict_proba(X)[0, 1])
    return {
        "longitude": data.longitude,
        "latitude": data.latitude,
        "landslide_probability": round(probability, 6),
        "risk_level": classify_risk(probability),
    }
