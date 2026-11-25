import pandas as pd
import geopandas as gpd
from pathlib import Path

INPUT = Path("data/landslides/processed/NER_landslides.csv")
OUTPUT = Path("data/landslides/processed/NER_landslides_clean.csv")
BOUNDARY = Path("data/boundaries/NER_boundary.gpkg")

# Load landslide data
df = pd.read_csv(INPUT)

print("Original rows:", len(df))

# Parse dates
df["event_date"] = pd.to_datetime(
    df["event_date"],
    errors="coerce",
    format="mixed"
)

# Convert coordinates to numeric
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

# Remove rows missing essential values
df = df.dropna(
    subset=["event_date", "latitude", "longitude"]
)

# Remove invalid geographic coordinates
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
]

# Normalize state names
state_mapping = {
    "Arunāchal Pradesh": "Arunachal Pradesh",
    "Nāgāland": "Nagaland",
    "Meghālaya": "Meghalaya",
    "Bengal": "West Bengal",
}

df["admin_division_name"] = (
    df["admin_division_name"]
    .replace(state_mapping)
)

# Manual corrections based on event title/location description
manual_corrections = {
    4392: "Arunachal Pradesh",
    7313: "Manipur",
}

df.loc[
    df["event_id"].isin(manual_corrections.keys()),
    "admin_division_name"
] = df["event_id"].map(manual_corrections)

# Remove duplicate event records
df = df.drop_duplicates(
    subset=["event_date", "latitude", "longitude"]
)

print("After basic cleaning:", len(df))

# Convert to GeoDataFrame
gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(
        df["longitude"],
        df["latitude"]
    ),
    crs="EPSG:4326"
)

# Load official boundary
boundary = gpd.read_file(BOUNDARY)

# Match coordinate reference systems
boundary = boundary.to_crs(gdf.crs)

# Combine boundary geometries
study_area = boundary.union_all()

# Keep only points inside the official boundary
gdf = gdf[
    gdf.geometry.within(study_area)
].copy()

print("After official boundary validation:", len(gdf))

# Remove geometry before CSV export
gdf = gdf.drop(columns="geometry")

# Sort chronologically
gdf = gdf.sort_values("event_date")

# Save cleaned dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
gdf.to_csv(OUTPUT, index=False)

print(f"Saved cleaned dataset to: {OUTPUT}")

print("\nDate range:")
print(
    gdf["event_date"].min(),
    "to",
    gdf["event_date"].max()
)

print("\nState counts:")
print(gdf["admin_division_name"].value_counts())

print("\nMissing values:")
print(gdf.isna().sum())