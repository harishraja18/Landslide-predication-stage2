import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

INPUT_FILE = "data/landslides/processed/NER_training_features.csv"

RANDOM_SEED = 42
TRAIN_FRACTION = 0.80

TARGET = "y"

FEATURES_WITHOUT_COORDINATES = [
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

dates = np.array(sorted(df["event_date"].dt.date.unique()))

rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(dates)

split = int(len(dates) * TRAIN_FRACTION)

train_dates = set(dates[:split])
validation_dates = set(dates[split:])

train = df[df["event_date"].dt.date.isin(train_dates)]
validation = df[df["event_date"].dt.date.isin(validation_dates)]

X_train = train[FEATURES_WITHOUT_COORDINATES]
y_train = train[TARGET]

X_validation = validation[FEATURES_WITHOUT_COORDINATES]
y_validation = validation[TARGET]

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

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

model.fit(X_train, y_train)

probability = model.predict_proba(X_validation)[:, 1]

roc_auc = roc_auc_score(
    y_validation,
    probability,
)

pr_auc = average_precision_score(
    y_validation,
    probability,
)

print("XGBoost baseline WITHOUT coordinates")
print("-------------------------------------")
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Training dates:", len(train_dates))
print("Validation dates:", len(validation_dates))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))
