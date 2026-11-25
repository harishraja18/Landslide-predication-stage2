from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road.csv"
)


def main():
    df = pd.read_csv(INPUT_FILE)
    df["event_date"] = pd.to_datetime(df["event_date"])

    dates = sorted(df["event_date"].dt.date.unique())

    rng = np.random.default_rng(42)
    shuffled_dates = dates.copy()
    rng.shuffle(shuffled_dates)

    split = int(len(shuffled_dates) * 0.8)

    train_dates = set(shuffled_dates[:split])
    val_dates = set(shuffled_dates[split:])

    train = df[df["event_date"].dt.date.isin(train_dates)].copy()
    val = df[df["event_date"].dt.date.isin(val_dates)].copy()

    print(f"Train dates: {len(train_dates)}")
    print(f"Validation dates: {len(val_dates)}")
    print(f"Train rows: {len(train)}")
    print(f"Validation rows: {len(val)}")
    print(f"Train positives: {train['y'].sum()}")
    print(f"Validation positives: {val['y'].sum()}")

    feature_columns = [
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
        "landcover_class",
        "distance_to_road_m",
    ]

    combined = pd.concat(
        [
            train[feature_columns],
            val[feature_columns],
        ],
        axis=0,
    )

    combined = pd.get_dummies(
        combined,
        columns=["landcover_class"],
        dtype=float,
    )

    X_train = combined.iloc[: len(train)].copy()
    X_val = combined.iloc[len(train) :].copy()

    y_train = train["y"].astype(int)
    y_val = val["y"].astype(int)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        random_state=42,
        tree_method="hist",
        scale_pos_weight=negative_count / positive_count,
    )

    print("\nTraining road-enhanced XGBoost...")
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, probabilities)
    pr_auc = average_precision_score(y_val, probabilities)

    print("\n=== ROAD-ENHANCED MODEL ===")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")

    print("\n=== PREVIOUS LAND-COVER MODEL ===")
    print("ROC-AUC: 0.7950")
    print("PR-AUC:  0.6200")

    print("\n=== CHANGE ===")
    print(f"ROC-AUC change: {roc_auc - 0.7950:+.4f}")
    print(f"PR-AUC change:  {pr_auc - 0.6200:+.4f}")

    importance = (
        pd.Series(model.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
    )

    print("\n=== FEATURE IMPORTANCE ===")
    print(importance.to_string())


if __name__ == "__main__":
    main()
