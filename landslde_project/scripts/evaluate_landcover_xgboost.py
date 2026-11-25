import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

INPUT_FILE = "data/landslides/processed/NER_training_features_landcover.csv"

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

# Exact same calendar-date split as the verified baseline.
dates = np.array(sorted(df["event_date"].dt.date.unique()))

rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(dates)

split = int(len(dates) * TRAIN_FRACTION)

train_dates = set(dates[:split])
validation_dates = set(dates[split:])

train = df[df["event_date"].dt.date.isin(train_dates)].copy()
validation = df[df["event_date"].dt.date.isin(validation_dates)].copy()

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Training positives:", int(train[TARGET].sum()))
print("Validation positives:", int(validation[TARGET].sum()))

# ---------------------------------------------------------
# Baseline model
# ---------------------------------------------------------

X_train_base = train[FEATURES]
X_validation_base = validation[FEATURES]

negative_count = int((train[TARGET] == 0).sum())
positive_count = int((train[TARGET] == 1).sum())
scale_pos_weight = negative_count / positive_count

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
    scale_pos_weight=scale_pos_weight,
)

baseline = xgb.XGBClassifier(**params)

baseline.fit(
    X_train_base,
    train[TARGET],
)

baseline_probability = baseline.predict_proba(
    X_validation_base
)[:, 1]

baseline_roc = roc_auc_score(
    validation[TARGET],
    baseline_probability,
)

baseline_pr = average_precision_score(
    validation[TARGET],
    baseline_probability,
)

# ---------------------------------------------------------
# Land-cover model
# ---------------------------------------------------------

landcover_columns = ["landcover_class"]

train_encoded = pd.get_dummies(
    train[FEATURES + landcover_columns],
    columns=landcover_columns,
    dtype=float,
)

validation_encoded = pd.get_dummies(
    validation[FEATURES + landcover_columns],
    columns=landcover_columns,
    dtype=float,
)

validation_encoded = validation_encoded.reindex(
    columns=train_encoded.columns,
    fill_value=0,
)

landcover = xgb.XGBClassifier(**params)

landcover.fit(
    train_encoded,
    train[TARGET],
)

landcover_probability = landcover.predict_proba(
    validation_encoded
)[:, 1]

landcover_roc = roc_auc_score(
    validation[TARGET],
    landcover_probability,
)

landcover_pr = average_precision_score(
    validation[TARGET],
    landcover_probability,
)

print("\nBaseline model")
print("--------------")
print("ROC-AUC:", round(baseline_roc, 4))
print("PR-AUC:", round(baseline_pr, 4))

print("\nLand-cover model")
print("----------------")
print("ROC-AUC:", round(landcover_roc, 4))
print("PR-AUC:", round(landcover_pr, 4))

print("\nChange from baseline")
print("--------------------")
print("ROC-AUC change:", round(landcover_roc - baseline_roc, 4))
print("PR-AUC change:", round(landcover_pr - baseline_pr, 4))
