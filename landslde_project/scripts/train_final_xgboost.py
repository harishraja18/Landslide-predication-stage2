from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road_waterway.csv"
)

OUTPUT_MODEL = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_final_xgboost.json"
)


def main():
    df = pd.read_csv(INPUT_FILE)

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

    print("Final model training")
    print("--------------------")
    print(f"Training rows: {len(X)}")
    print(f"Positive samples: {y.sum()}")
    print(f"Negative samples: {(y == 0).sum()}")
    print(f"Features: {X.shape[1]}")
    print()

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=500,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
        scale_pos_weight=3,
        random_state=42,
        tree_method="hist",
    )

    model.fit(X, y)

    model.save_model(OUTPUT_MODEL)

    print(f"Model saved to: {OUTPUT_MODEL}")

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
    ).sort_values(ascending=False)

    print("\nFeature importance")
    print("------------------")
    print(importance.to_string())


if __name__ == "__main__":
    main()
