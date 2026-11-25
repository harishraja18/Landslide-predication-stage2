import geopandas as gpd
import pandas as pd
from pathlib import Path


# ----------------------------------------
# Project paths
# ----------------------------------------

project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

states_folder = (
    project_folder / "data/boundaries/states"
)

processed_folder = (
    project_folder / "data/landslides/processed"
)

output_folder = (
    project_folder / "data/landslides/processed"
)

output_folder.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# Read state-wise landslide files
# ----------------------------------------

state_files = sorted(
    processed_folder.glob("*_landslides.gpkg")
)

state_files = [
    file for file in state_files
    if file.name != "northeast_india_landslides.gpkg"
]

all_landslides = []

print("Reading state-wise landslide datasets...\n")

for file in state_files:

    state_name = file.stem.replace("_landslides", "")

    print(f"Reading: {state_name}")

    gdf = gpd.read_file(
        file,
        layer="landslides"
    )

    if gdf.empty:
        print("  No records found.")
        continue

    gdf["state"] = state_name

    all_landslides.append(gdf)

    print(f"  Records: {len(gdf)}")


# ----------------------------------------
# Combine datasets
# ----------------------------------------

if not all_landslides:
    raise ValueError("No landslide datasets were found.")

combined = gpd.GeoDataFrame(
    pd.concat(all_landslides, ignore_index=True),
    crs=all_landslides[0].crs
)


# ----------------------------------------
# Remove duplicate geometries
# ----------------------------------------

before = len(combined)

combined = combined.drop_duplicates(
    subset=["state", "geometry"]
).reset_index(drop=True)

after = len(combined)

print("\nDuplicate records removed:", before - after)


# ----------------------------------------
# Save combined GeoPackage
# ----------------------------------------

output_gpkg = (
    output_folder / "NER_landslide_training_dataset.gpkg"
)

combined.to_file(
    output_gpkg,
    layer="landslides",
    driver="GPKG"
)

print(f"\nSaved GeoPackage:")
print(output_gpkg)


# ----------------------------------------
# Save CSV without geometry
# ----------------------------------------

output_csv = (
    output_folder / "NER_landslide_training_dataset.csv"
)

csv_data = combined.drop(
    columns="geometry"
)

csv_data.to_csv(
    output_csv,
    index=False
)

print("\nSaved CSV:")
print(output_csv)


# ----------------------------------------
# Summary
# ----------------------------------------

print("\n" + "=" * 50)
print("FINAL LANDSLIDE DATASET SUMMARY")
print("=" * 50)

print("Total records:", len(combined))
print("Columns:", len(combined.columns))

print("\nState-wise counts:")
print(combined["state"].value_counts())

print("\nTarget column distribution:")
print(combined["y"].value_counts())

print("\nCRS:", combined.crs)