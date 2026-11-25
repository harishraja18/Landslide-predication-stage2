import pandas as pd
import geopandas as gpd
import rasterio

INPUT_FILE = "data/landslides/processed/NER_training_samples.csv"
OUTPUT_FILE = "data/landslides/processed/NER_training_terrain_features.csv"

RASTERS = {
    "elevation_m": "data/dem/NER_DEM.tif",
    "slope_deg": "data/dem/NER_slope.tif",
    "aspect_deg": "data/dem/NER_aspect.tif",
}

# Load training samples
df = pd.read_csv(INPUT_FILE)

points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(
        df["longitude"],
        df["latitude"],
    ),
    crs="EPSG:4326",
)

# Extract raster values at each point
for feature_name, raster_path in RASTERS.items():
    with rasterio.open(raster_path) as src:
        if src.crs != points.crs:
            points_for_raster = points.to_crs(src.crs)
        else:
            points_for_raster = points

        coordinates = [
            (geom.x, geom.y)
            for geom in points_for_raster.geometry
        ]

        values = [value[0] for value in src.sample(coordinates)]

        nodata = src.nodata
        values = [float('nan') if nodata is not None and value == nodata else value for value in values]

        points[feature_name] = values

# Remove geometry before saving
result = pd.DataFrame(points.drop(columns="geometry"))

result.to_csv(OUTPUT_FILE, index=False)

print("Terrain predictors extracted")
print("--------------------------------")
print("Output:", OUTPUT_FILE)
print("Rows:", len(result))
print("Columns:", result.columns.tolist())

for column in RASTERS:
    print(
        f"{column}:",
        "min =", result[column].min(),
        "max =", result[column].max(),
        "missing =", int(result[column].isna().sum()),
    )
