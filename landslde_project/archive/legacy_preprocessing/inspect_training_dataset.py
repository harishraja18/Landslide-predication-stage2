import geopandas as gpd
from pathlib import Path

project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

dataset_path = (
    project_folder
    / "data/landslides/processed/NER_landslide_training_dataset.gpkg"
)

gdf = gpd.read_file(dataset_path, layer="landslides")

print("=" * 60)
print("TRAINING DATASET INSPECTION")
print("=" * 60)

print("\nShape:", gdf.shape)
print("\nColumns:")
print(list(gdf.columns))

print("\nCRS:")
print(gdf.crs)

print("\nGeometry types:")
print(gdf.geometry.geom_type.value_counts())

print("\nMissing values:")
print(gdf.isna().sum())

print("\nTarget distribution:")
print(gdf["y"].value_counts())

print("\nTarget percentages:")
print(gdf["y"].value_counts(normalize=True).mul(100).round(2))

print("\nState-wise target distribution:")
print(
    gdf.groupby(["state", "y"])
    .size()
    .unstack(fill_value=0)
)

print("\nSample rows:")
print(gdf.drop(columns="geometry").head())