import pandas as pd

INPUT_FILE = "data/landslides/processed/NER_training_location_dates.csv"
RAINFALL_FILE = "data/rainfall/processed/NER_rainfall_features.csv"
OUTPUT_FILE = "data/landslides/processed/NER_training_features.csv"

samples = pd.read_csv(
    INPUT_FILE,
    parse_dates=["event_date"],
)

rainfall = pd.read_csv(
    RAINFALL_FILE,
    parse_dates=["date"],
)

# Match the landslide timestamp to the rainfall calendar date.
samples["date"] = samples["event_date"].dt.normalize()

# Join one day's regional rainfall features to every sample from that date.
result = samples.merge(
    rainfall,
    on="date",
    how="left",
    validate="many_to_one",
)

# Remove the temporary join column.
result = result.drop(columns=["date"])

# Verify that every training sample received rainfall data.
rainfall_columns = [
    c for c in rainfall.columns
    if c != "date"
]

missing = result[rainfall_columns].isna().any(axis=1).sum()

if missing:
    raise ValueError(
        f"{missing} training rows are missing rainfall features."
    )

result.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("Training feature dataset created")
print("---------------------------------")
print("Output:", OUTPUT_FILE)
print("Rows:", len(result))
print("Columns:", len(result.columns))
print("Positive rows:", int((result["y"] == 1).sum()))
print("Negative rows:", int((result["y"] == 0).sum()))
print("Rows missing rainfall:", missing)

print("\nColumns:")
for column in result.columns:
    print(" -", column)
