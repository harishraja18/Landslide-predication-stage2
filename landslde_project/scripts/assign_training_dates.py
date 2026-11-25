import pandas as pd

INPUT_FILE = "data/landslides/processed/NER_training_terrain_features.csv"
OUTPUT_FILE = "data/landslides/processed/NER_training_location_dates.csv"

RANDOM_SEED = 42

df = pd.read_csv(INPUT_FILE, parse_dates=["event_date"])

positives = df[df["y"] == 1].copy()
negatives = df[df["y"] == 0].copy()

if len(positives) * 3 != len(negatives):
    raise ValueError(
        f"Expected exactly 3 negatives per positive, "
        f"but found {len(positives)} positives and {len(negatives)} negatives."
    )

# Reproducibly shuffle the negative locations.
negatives = negatives.sample(
    frac=1,
    random_state=RANDOM_SEED,
).reset_index(drop=True)

# Assign three unique background locations to each positive event.
negative_dates = []

for i, positive_date in enumerate(positives["event_date"]):
    start = i * 3
    end = start + 3

    block = negatives.iloc[start:end].copy()
    block["event_date"] = positive_date

    negative_dates.append(block)

negative_dates = pd.concat(
    negative_dates,
    ignore_index=True,
)

result = pd.concat(
    [positives, negative_dates],
    ignore_index=True,
)

result = result.sort_values(
    ["event_date", "y"],
    ascending=[True, False],
).reset_index(drop=True)

result.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("Location-date dataset created")
print("--------------------------------")
print("Output:", OUTPUT_FILE)
print("Rows:", len(result))
print("Positive rows:", int((result["y"] == 1).sum()))
print("Negative rows:", int((result["y"] == 0).sum()))
print("Unique dates:", result["event_date"].dt.date.nunique())
print("Random seed:", RANDOM_SEED)
