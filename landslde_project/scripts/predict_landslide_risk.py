from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_final_xgboost.json"
)

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "prediction_input.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "prediction_output.csv"
)

FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "rainfall_mean",
    "rainfall_max",
    "rainfall_daily",
    "rainfall_3day",
    "rainfall_7day",
    "rainfall_15day",
    "rainfall_30day",
    "rainfall_max_3day",
    "rainfall_max_7day",
    "rainfall_max_30day",
    "rainfall_intensity",
    "rainfall_event",
    "rainy_days_7day",
    "distance_to_road_m",
    "distance_to_waterway_m",
]

LANDCOVER_CLASSES = [
    10,
    30,
    40,
    50,
    60,
    70,
    80,
    100,
]

MODEL_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    f"landcover_class_{value}"
    for value in LANDCOVER_CLASSES
]


def classify_risk(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    if probability < 0.80:
        return "High"
    return "Very High"


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction input not found: {INPUT_FILE}"
        )

    model = XGBClassifier()
    model.load_model(MODEL_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_input_columns = FEATURE_COLUMNS + ["landcover_class"]

    missing_columns = [
        column
        for column in required_input_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required input columns: "
            + ", ".join(missing_columns)
        )

    X = df[FEATURE_COLUMNS].copy()

    landcover_dummies = pd.get_dummies(
        df["landcover_class"],
        prefix="landcover_class",
        dtype=int,
    )

    landcover_dummies = landcover_dummies.reindex(
        columns=[
            f"landcover_class_{value}"
            for value in LANDCOVER_CLASSES
        ],
        fill_value=0,
    )

    X = pd.concat(
        [X, landcover_dummies],
        axis=1,
    )

    X = X.reindex(
        columns=MODEL_FEATURE_COLUMNS,
    )

    probabilities = model.predict_proba(X)[:, 1]

    output = df.copy()
    output["landslide_probability"] = probabilities
    output["risk_level"] = [
        classify_risk(probability)
        for probability in probabilities
    ]

    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("Landslide risk prediction completed")
    print("------------------------------------")
    print(f"Input rows:  {len(df)}")
    print(f"Output file: {OUTPUT_FILE}")
    print()
    print(output[
        [
            "longitude",
            "latitude",
            "landslide_probability",
            "risk_level",
        ]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
