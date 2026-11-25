from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.mask import mask

DEM_INPUT = Path("data/dem/NER_DEM_mosaic.tif")
BOUNDARY = Path("data/boundaries/NER_boundary.gpkg")
DEM_OUTPUT = Path("data/dem/NER_DEM.tif")


# Read Northeast India boundary
gdf = gpd.read_file(BOUNDARY)

if gdf.empty:
    raise RuntimeError("NER boundary is empty.")

# Reproject boundary to the DEM CRS if necessary
with rasterio.open(DEM_INPUT) as src:
    if gdf.crs != src.crs:
        gdf = gdf.to_crs(src.crs)

    geometries = [geom.__geo_interface__ for geom in gdf.geometry if geom is not None]

    if not geometries:
        raise RuntimeError("No valid geometries found in NER boundary.")

    clipped, transform = mask(
        src,
        geometries,
        crop=True,
        nodata=src.nodata,
    )

    profile = src.profile.copy()

    profile.update(
        height=clipped.shape[1],
        width=clipped.shape[2],
        transform=transform,
        compress="deflate",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )

DEM_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with rasterio.open(DEM_OUTPUT, "w", **profile) as dst:
    dst.write(clipped)

print("NER DEM created successfully:")
print(DEM_OUTPUT)