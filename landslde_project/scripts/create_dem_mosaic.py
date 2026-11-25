from pathlib import Path
import re

import rasterio
from rasterio.merge import merge

RAW_DIR = Path("data/dem/raw_srtm")
OUTPUT = Path("data/dem/NER_DEM_mosaic.tif")

pattern = re.compile(
    r"n(2[1-9])_e(08[89]|09[0-7])_1arc_v3\.tif$"
)

files = sorted(
    p for p in RAW_DIR.glob("*.tif")
    if pattern.fullmatch(p.name.lower())
)

print(f"Found {len(files)} NER DEM tiles.")

if len(files) != 90:
    raise RuntimeError(
        f"Expected 90 NER DEM tiles, but found {len(files)}."
    )

srcs = []

try:
    for path in files:
        print(f"Opening: {path.name}")
        srcs.append(rasterio.open(path))

    mosaic, transform = merge(srcs)

    profile = srcs[0].profile.copy()

    profile.update(
        driver="GTiff",
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        transform=transform,
        compress="deflate",
        predictor=2,
        BIGTIFF="IF_SAFER",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(OUTPUT, "w", **profile) as dst:
        dst.write(mosaic)

finally:
    for src in srcs:
        src.close()

print("\nMosaic created successfully:")
print(OUTPUT)