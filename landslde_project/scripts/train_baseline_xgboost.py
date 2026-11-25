import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

INPUT_FILE = "data/landslides/processed/NER_training_features.csv"
MODEL_FILE = "data/landslides/processed/NER_baseline_xgboost.json"
PREDICTIONS_FILE = "data/landslides/processed/NER_baseline_validation_predictions.csv"

RANDOM_SEED = 42
TRAIN_FRACTION = 0.80

TARGET = "y"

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

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["event_date"],
)

# Reproduce the verified date-based train/validation split.
dates = np.array(sorted(df["event_date"].dt.date.unique()))

rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(dates)

split = int(len(dates) * TRAIN_FRACTION)

train_dates = set(dates[:split])
validation_dates = set(dates[split:])

train = df[df["event_date"].dt.date.isin(train_dates)].copy()
validation = df[df["event_date"].dt.date.isin(validation_dates)].copy()

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

# Scale the positive class contribution to account for the 3:1
# negative-to-positive sampling ratio.
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
scale_pos_weight = negative_count / positive_count

model = xgb.XGBClassifier(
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
    scale_pos_weight=scale_pos_weight,
)

model.fit(
    X_train,
    y_train,
)

validation_probability = model.predict_proba(X_validation)[:, 1]
validation_prediction = (validation_probability >= 0.5).astype(int)

roc_auc = roc_auc_score(
    y_validation,
    validation_probability,
)

pr_auc = average_precision_score(
    y_validation,
    validation_probability,
)

precision = precision_score(
    y_validation,
    validation_prediction,
    zero_division=0,
)

recall = recall_score(
    y_validation,
    validation_prediction,
    zero_division=0,
)

matrix = confusion_matrix(
    y_validation,
    validation_prediction,
)

model.save_model(MODEL_FILE)

predictions = validation[
    [
        "event_id",
        "event_date",
        "longitude",
        "latitude",
        "y",
    ]
].copy()

predictions["predicted_probability"] = validation_probability
predictions["predicted_class"] = validation_prediction

predictions.to_csv(
    PREDICTIONS_FILE,
    index=False,
)

metrics = {
    "random_seed": RANDOM_SEED,
    "train_dates": len(train_dates),
    "validation_dates": len(validation_dates),
    "train_rows": len(train),
    "validation_rows": len(validation),
    "train_positive": positive_count,
    "train_negative": negative_count,
    "validation_positive": int((y_validation == 1).sum()),
    "validation_negative": int((y_validation == 0).sum()),
    "scale_pos_weight": scale_pos_weight,
    "roc_auc": roc_auc,
    "pr_auc": pr_auc,
    "precision_at_0.5": precision,
    "recall_at_0.5": recall,
    "confusion_matrix": matrix.tolist(),
}

print("Baseline XGBoost model trained")
print("--------------------------------")
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Training dates:", len(train_dates))
print("Validation dates:", len(validation_dates))
print("Scale positive weight:", round(scale_pos_weight, 4))

print("\nValidation metrics:")
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))
print("Precision @ 0.5:", round(precision, 4))
print("Recall @ 0.5:", round(recall, 4))

print("\nConfusion matrix [rows=true, columns=predicted]:")
print(matrix)

print("\nModel:", MODEL_FILE)
print("Predictions:", PREDICTIONS_FILE)
