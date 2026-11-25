"""Temporal future-risk POC for the NER landslide project.

This script is intentionally conservative and intentionally scoped to the project's
current data limits. It does NOT claim to be a production future-forecast model.
Instead, it creates a date-based temporal validation setup so the pipeline is
oriented toward future prediction rather than random splitting.

The current dataset is still a historical positive-vs-background susceptibility
prototype; the purpose here is to start the future-risk workflow with the best
available data and a scientifically defensible validation strategy.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road_waterway.csv"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_future_risk_poc.json"
)

PREDICTION_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_future_risk_poc_predictions.csv"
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

    X = pd.concat([X, landcover_dummies], axis=1)

    return X


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["event_date"])
    df = df.sort_values("event_date").reset_index(drop=True)

    unique_dates = sorted(df["event_date"].dt.date.unique())
    train_end = int(len(unique_dates) * 0.7)
    val_end = int(len(unique_dates) * 0.85)

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    train = df[df["event_date"].dt.date.isin(train_dates)].copy()
    val = df[df["event_date"].dt.date.isin(val_dates)].copy()
    test = df[df["event_date"].dt.date.isin(test_dates)].copy()

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("Date split produced empty train/validation/test sets.")

    X_train = build_features(train)
    X_val = build_features(val)
    X_test = build_features(test)

    y_train = train["y"].astype(int)
    y_val = val["y"].astype(int)
    y_test = test["y"].astype(int)

    # This is an operationally sensible positive-class weighting for the current
    # 3:1 background ratio in the existing dataset.
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count if positive_count else 1.0

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=500,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    test_probability = model.predict_proba(X_test)[:, 1]
    test_prediction = (test_probability >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, test_probability)
    pr_auc = average_precision_score(y_test, test_probability)
    precision = precision_score(y_test, test_prediction, zero_division=0)
    recall = recall_score(y_test, test_prediction, zero_division=0)

    model.save_model(MODEL_FILE)

    output = test[["event_id", "event_date", "longitude", "latitude", "y"]].copy()
    output["predicted_probability"] = test_probability
    output["predicted_class"] = test_prediction
    output.to_csv(PREDICTION_FILE, index=False)

    print("Temporal future-risk POC")
    print("=======================")
    print(f"Train dates: {len(train_dates)}")
    print(f"Validation dates: {len(val_dates)}")
    print(f"Test dates: {len(test_dates)}")
    print(f"Train rows: {len(train)}")
    print(f"Validation rows: {len(val)}")
    print(f"Test rows: {len(test)}")
    print(f"Train positive: {int(y_train.sum())}")
    print(f"Train negative: {int((y_train == 0).sum())}")
    print(f"Test positive: {int(y_test.sum())}")
    print(f"Test negative: {int((y_test == 0).sum())}")
    print(f"Scale pos weight: {scale_pos_weight:.4f}")
    print()
    print("Test metrics")
    print("------------")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"Precision @ 0.5: {precision:.4f}")
    print(f"Recall @ 0.5: {recall:.4f}")
    print()
    print(f"Saved model: {MODEL_FILE}")
    print(f"Saved predictions: {PREDICTION_FILE}")


if __name__ == "__main__":
    main()
