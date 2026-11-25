import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

INPUT_FILE = "data/landslides/processed/NER_training_features_landcover.csv"

RANDOM_SEED = 42

FEATURES = [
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
]

df = pd.read_csv(INPUT_FILE)

# Assign each sample to a 2° x 2° spatial region.
df["region_lon"] = (
    np.floor(df["longitude"]).astype(int) // 2
) * 2

df["region_lat"] = (
    np.floor(df["latitude"]).astype(int) // 2
) * 2

df["spatial_region"] = (
    df["region_lat"].astype(str)
    + "_"
    + df["region_lon"].astype(str)
)

regions = sorted(df["spatial_region"].unique())

params = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_SEED,
    tree_method="hist",
)

results = []

for region in regions:
    train = df[df["spatial_region"] != region].copy()
    validation = df[df["spatial_region"] == region].copy()

    # Skip regions without both classes.
    if validation["y"].nunique() < 2:
        print(
            f"Skipping {region}: "
            f"validation set has only one class."
        )
        continue

    train_positive = int(train["y"].sum())
    train_negative = int((train["y"] == 0).sum())

    if train_positive == 0:
        print(f"Skipping {region}: no positive training samples.")
        continue

    params["scale_pos_weight"] = train_negative / train_positive

    train_encoded = pd.get_dummies(
        train[FEATURES + ["landcover_class"]],
        columns=["landcover_class"],
        dtype=float,
    )

    validation_encoded = pd.get_dummies(
        validation[FEATURES + ["landcover_class"]],
        columns=["landcover_class"],
        dtype=float,
    )

    validation_encoded = validation_encoded.reindex(
        columns=train_encoded.columns,
        fill_value=0,
    )

    model = xgb.XGBClassifier(**params)

    model.fit(
        train_encoded,
        train["y"],
    )

    probability = model.predict_proba(
        validation_encoded
    )[:, 1]

    roc = roc_auc_score(
        validation["y"],
        probability,
    )

    pr = average_precision_score(
        validation["y"],
        probability,
    )

    results.append(
        {
            "region": region,
            "validation_samples": len(validation),
            "validation_positive": int(validation["y"].sum()),
            "validation_negative": int(
                (validation["y"] == 0).sum()
            ),
            "roc_auc": roc,
            "pr_auc": pr,
        }
    )

results_df = pd.DataFrame(results)

print("\nSpatial validation results")
print("==========================")
print(results_df.to_string(index=False))

print("\nOverall summary")
print("===============")
print("Regions evaluated:", len(results_df))
print(
    "Mean ROC-AUC:",
    round(results_df["roc_auc"].mean(), 4),
)
print(
    "Median ROC-AUC:",
    round(results_df["roc_auc"].median(), 4),
)
print(
    "Mean PR-AUC:",
    round(results_df["pr_auc"].mean(), 4),
)
print(
    "Median PR-AUC:",
    round(results_df["pr_auc"].median(), 4),
)
