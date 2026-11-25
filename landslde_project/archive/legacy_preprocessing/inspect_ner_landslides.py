import pandas as pd
from pathlib import Path

PROJECT_FOLDER = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

LANDSLIDE_FILE = (
    PROJECT_FOLDER /
    "data/landslides/Global_Landslide_Catalog_Export_rows.csv"
)

OUTPUT_FILE = (
    PROJECT_FOLDER /
    "data/landslides/processed/NER_landslides.csv"
)

df = pd.read_csv(LANDSLIDE_FILE)

print("Original rows:", len(df))

# Northeast India approximate bounding box
ner = df[
    (df["longitude"] >= 88.0169) &
    (df["longitude"] <= 97.4152) &
    (df["latitude"] >= 21.9462) &
    (df["latitude"] <= 29.4634)
].copy()

# Convert dates
ner["event_date"] = pd.to_datetime(
    ner["event_date"],
    errors="coerce"
)

ner = ner.dropna(
    subset=["event_date", "latitude", "longitude"]
)

ner = ner.sort_values("event_date")

ner.to_csv(OUTPUT_FILE, index=False)

print("Northeast India landslide rows:", len(ner))
print("Date range:", ner["event_date"].min(), "to", ner["event_date"].max())
print("Saved:", OUTPUT_FILE)

print("\nState counts:")
print(ner["admin_division_name"].value_counts())

print("\nFirst records:")
print(
    ner[
        [
            "event_date",
            "latitude",
            "longitude",
            "admin_division_name",
            "landslide_trigger"
        ]
    ].head()
)