import geopandas as gpd
from pathlib import Path

project_folder = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

input_boundary = (
    project_folder / "data/boundaries/NER_boundary.gpkg"
)

output_boundary = (
    project_folder / "data/rainfall/processed/NER_rainfall_boundary.gpkg"
)

gdf = gpd.read_file(
    input_boundary,
    layer="NER_boundary"
)

print("Original CRS:", gdf.crs)
print("Original records:", len(gdf))

# Convert to geographic coordinates for rainfall products.
gdf = gdf.to_crs("EPSG:4326")

# Combine all state geometries into one Northeast India boundary.
boundary = gdf.dissolve()

boundary.to_file(
    output_boundary,
    layer="NER_boundary",
    driver="GPKG"
)

print("\nSaved rainfall boundary:")
print(output_boundary)

print("\nCRS:", boundary.crs)
print("Bounds:", boundary.total_bounds)
print("Geometry type:", boundary.geometry.geom_type.iloc[0])