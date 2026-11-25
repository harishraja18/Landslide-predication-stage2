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

    df["spatial_lat_block"] = np.floor(df["latitude"] / 2) * 2
    df["spatial_lon_block"] = np.floor(df["longitude"] / 2) * 2

    regions = (
        df[["spatial_lat_block", "spatial_lon_block"]]
        .drop_duplicates()
        .sort_values(["spatial_lat_block", "spatial_lon_block"])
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
        "landcover_class",
        "distance_to_road_m",
        "distance_to_waterway_m",
    ]

    results = []

    for _, region in regions.iterrows():
        lat_block = region["spatial_lat_block"]
        lon_block = region["spatial_lon_block"]

        test_mask = (
            (df["spatial_lat_block"] == lat_block)
            & (df["spatial_lon_block"] == lon_block)
        )

        test = df[test_mask].copy()
        train = df[~test_mask].copy()

        # AUC is undefined when the test region contains only one class.
        if test["y"].nunique() < 2:
            print(
                f"SKIP {int(lat_block)}_{int(lon_block)}: "
                f"only one class ({len(test)} samples)"
            )
            continue

        combined = pd.concat(
            [
                train[feature_columns],
                test[feature_columns],
            ],
            axis=0,
        )

        combined = pd.get_dummies(
            combined,
            columns=["landcover_class"],
            dtype=float,
        )

        X_train = combined.iloc[: len(train)]
        X_test = combined.iloc[len(train) :]

        y_train = train["y"].astype(int)
        y_test = test["y"].astype(int)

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

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(y_test, probabilities)
        pr_auc = average_precision_score(y_test, probabilities)

        positives = int(test["y"].sum())
        negatives = int((test["y"] == 0).sum())

        results.append(
            {
                "region": f"{int(lat_block)}_{int(lon_block)}",
                "samples": len(test),
                "positives": positives,
                "negatives": negatives,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

        print(
            f"{int(lat_block)}_{int(lon_block)} | "
            f"samples={len(test)} | "
            f"pos={positives} | neg={negatives} | "
            f"ROC-AUC={roc_auc:.6f} | "
            f"PR-AUC={pr_auc:.6f}"
        )

    results_df = pd.DataFrame(results)

    print("\n=== ROAD-ENHANCED SPATIAL VALIDATION ===")

    if results_df.empty:
        print("No regions with both classes were available.")
        return

    print(f"Regions evaluated: {len(results_df)}")
    print(f"Mean ROC-AUC: {results_df['roc_auc'].mean():.4f}")
    print(f"Median ROC-AUC: {results_df['roc_auc'].median():.4f}")
    print(f"Mean PR-AUC: {results_df['pr_auc'].mean():.4f}")
    print(f"Median PR-AUC: {results_df['pr_auc'].median():.4f}")

    print("\n=== PREVIOUS SPATIAL VALIDATION ===")
    print("Mean ROC-AUC: 0.6076")
    print("Mean PR-AUC:  0.4177")


if __name__ == "__main__":
    main()
