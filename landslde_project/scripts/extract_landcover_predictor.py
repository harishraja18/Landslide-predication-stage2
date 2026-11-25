import geopandas as gpd
import pandas as pd
import rasterio

TRAINING_POINTS = "data/landslides/processed/NER_training_features.csv"
LANDCOVER_RASTER = "data/landcover/processed/NER_WorldCover_2021.tif"
OUTPUT = "data/landslides/processed/NER_training_landcover_features.csv"

df = pd.read_csv(TRAINING_POINTS)

points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs="EPSG:4326",
)

with rasterio.open(LANDCOVER_RASTER) as src:
    coords = [(geom.x, geom.y) for geom in points.geometry]
    values = list(src.sample(coords))

landcover = [int(v[0]) for v in values]

points["landcover_class"] = landcover

output = points.drop(columns="geometry")
output.to_csv(OUTPUT, index=False)

print("Created:", OUTPUT)
print("Rows:", len(output))
print("Columns:", len(output.columns))
print("Land-cover class counts:")
print(output["landcover_class"].value_counts(dropna=False).sort_index().to_string())
