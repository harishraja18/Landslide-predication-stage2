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
    / "NER_training_features_landcover_road_waterway.csv"
)


def main():
    df = pd.read_csv(INPUT_FILE)
    df["event_date"] = pd.to_datetime(df["event_date"])

    landcover_dummies = pd.get_dummies(
        df["landcover_class"],
        prefix="landcover_class",
        dtype=int,
    )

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
        "distance_to_road_m",
        "distance_to_waterway_m",
    ]

    X = pd.concat(
        [
            df[feature_columns],
            landcover_dummies,
        ],
        axis=1,
    )

    y = df["y"].astype(int)

    # Same calendar-date split used by previous temporal evaluations.
    unique_dates = np.array(
        sorted(df["event_date"].dt.date.unique())
    )

    rng = np.random.default_rng(42)
    rng.shuffle(unique_dates)

    split_index = int(len(unique_dates) * 0.8)

    train_dates = set(unique_dates[:split_index])
    validation_dates = set(unique_dates[split_index:])

    train_mask = df["event_date"].dt.date.isin(train_dates)
    validation_mask = df["event_date"].dt.date.isin(validation_dates)

    X_train = X.loc[train_mask]
    X_validation = X.loc[validation_mask]

    y_train = y.loc[train_mask]
    y_validation = y.loc[validation_mask]

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        scale_pos_weight=3,
        random_state=42,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    roc_auc = roc_auc_score(
        y_validation,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_validation,
        probabilities,
    )

    print("Temporal validation")
    print("-------------------")
    print(f"Training dates:   {len(train_dates)}")
    print(f"Validation dates: {len(validation_dates)}")
    print(f"Training rows:    {len(X_train)}")
    print(f"Validation rows:  {len(X_validation)}")
    print(f"Training positives:   {y_train.sum()}")
    print(f"Validation positives: {y_validation.sum()}")
    print()
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
    ).sort_values(ascending=False)

    print("\nFeature importance")
    print("------------------")
    print(importance.to_string())


if __name__ == "__main__":
    main()
