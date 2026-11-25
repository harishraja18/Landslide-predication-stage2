from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_future_risk_poc.json"
)
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road_waterway.csv"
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

LANDCOVER_CLASSES = [10, 30, 40, 50, 60, 70, 80, 100]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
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

    return pd.concat([X, landcover_dummies], axis=1)


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["event_date"]).sort_values("event_date").reset_index(drop=True)

    unique_dates = sorted(df["event_date"].dt.date.unique())
    train_end = int(len(unique_dates) * 0.7)
    val_end = int(len(unique_dates) * 0.85)

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    train = df[df["event_date"].dt.date.isin(train_dates)].copy()
    val = df[df["event_date"].dt.date.isin(val_dates)].copy()
    test = df[df["event_date"].dt.date.isin(test_dates)].copy()

    X_train = build_features(train)
    y_train = train["y"].astype(int)

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=500,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    importance = (
        pd.Series(model.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
    )

    print("Future-risk model feature importance")
    print("===================================")
    print(importance.to_string())


if __name__ == "__main__":
    main()
