import geopandas as gpd
from pathlib import Path

project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

input_file = project_folder / "data/landslides/India_dataset.gpkg"

if not input_file.exists():
    raise FileNotFoundError(f"File not found: {input_file}")

print("=" * 50)
print("AVAILABLE LAYERS")
print("=" * 50)

layers = gpd.list_layers(input_file)
print(layers)

print("\nReading the first layer...")

first_layer = layers.iloc[0]["name"]

gdf = gpd.read_file(input_file, layer=first_layer)

print("\nLayer name:")
print(first_layer)

print("\nNumber of rows:")
print(len(gdf))

print("\nColumns:")
print(gdf.columns.tolist())

print("\nCRS:")
print(gdf.crs)

print("\nGeometry types:")
print(gdf.geometry.geom_type.value_counts())

print("\nFirst five rows:")
print(gdf.head())

print("\nDataset bounds:")
print(gdf.total_bounds)

print("\nMissing values:")
print(gdf.isnull().sum())