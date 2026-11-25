import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import Geod

INPUT = "data/dem/NER_DEM.tif"
SLOPE_OUTPUT = "data/dem/NER_slope.tif"
ASPECT_OUTPUT = "data/dem/NER_aspect.tif"

BLOCK_SIZE = 512

geod = Geod(ellps="WGS84")


with rasterio.open(INPUT) as src:

    if src.crs is None or src.crs.to_epsg() != 4326:
        raise ValueError(
            f"Expected EPSG:4326 DEM, found {src.crs}"
        )

    width = src.width
    height = src.height
    transform = src.transform
    profile = src.profile.copy()

    print(f"DEM size: {width} x {height}")

    # ---------------------------------------------------------
    # Calculate ground spacing for every DEM row.
    # ---------------------------------------------------------

    global_rows = np.arange(height)

    latitudes = (
        transform.f
        + (global_rows + 0.5) * transform.e
    )

    reference_lon = (
        transform.c + 0.5 * transform.a
    )

    dx = np.empty(height, dtype=np.float64)
    dy = np.empty(height, dtype=np.float64)

    print("Calculating geographic ground spacing...")

    for r, lat in enumerate(latitudes):

        _, _, east_west = geod.inv(
            reference_lon,
            lat,
            reference_lon + abs(transform.a),
            lat,
        )

        _, _, north_south = geod.inv(
            reference_lon,
            lat,
            reference_lon,
            lat + abs(transform.e),
        )

        dx[r] = abs(east_west)
        dy[r] = abs(north_south)

    print("Ground spacing calculated.")

    # ---------------------------------------------------------
    # Output raster configuration.
    # ---------------------------------------------------------

    output_profile = profile.copy()

    output_profile.update(
        dtype="float32",
        count=1,
        nodata=-9999.0,
        compress="deflate",
        predictor=3,
        BIGTIFF="IF_SAFER",
    )

    # Number of blocks.
    row_blocks = (
        height + BLOCK_SIZE - 1
    ) // BLOCK_SIZE

    col_blocks = (
        width + BLOCK_SIZE - 1
    ) // BLOCK_SIZE

    total_blocks = row_blocks * col_blocks

    processed_blocks = 0

    # ---------------------------------------------------------
    # Create output rasters.
    # ---------------------------------------------------------

    with rasterio.open(
        SLOPE_OUTPUT,
        "w",
        **output_profile,
    ) as slope_dst, rasterio.open(
        ASPECT_OUTPUT,
        "w",
        **output_profile,
    ) as aspect_dst:

        # -----------------------------------------------------
        # Process DEM in blocks.
        # -----------------------------------------------------

        for row_off in range(
            0,
            height,
            BLOCK_SIZE,
        ):

            for col_off in range(
                0,
                width,
                BLOCK_SIZE,
            ):

                # One-cell overlap around the block.
                r0 = max(
                    0,
                    row_off - 1,
                )

                c0 = max(
                    0,
                    col_off - 1,
                )

                r1 = min(
                    height,
                    row_off + BLOCK_SIZE + 1,
                )

                c1 = min(
                    width,
                    col_off + BLOCK_SIZE + 1,
                )

                read_window = Window(
                    c0,
                    r0,
                    c1 - c0,
                    r1 - r0,
                )

                dem = src.read(
                    1,
                    window=read_window,
                    masked=True,
                ).astype(np.float64)

                z = dem.filled(np.nan)

                # Ground spacing corresponding to rows in this block.
                block_dx = dx[r0:r1]
                block_dy = dy[r0:r1]

                # -------------------------------------------------
                # East-west derivative.
                # -------------------------------------------------

                dz_dx = np.full_like(
                    z,
                    np.nan,
                    dtype=np.float64,
                )

                valid_x = (
                    np.isfinite(z[:, :-2])
                    & np.isfinite(z[:, 2:])
                )

                numerator_x = (
                    z[:, 2:]
                    - z[:, :-2]
                )

                denominator_x = (
                    2.0 * block_dx[:, None]
                )

                gradient_x = (
                    numerator_x
                    / denominator_x
                )

                dz_dx[:, 1:-1] = np.where(
                    valid_x,
                    gradient_x,
                    np.nan,
                )

                # -------------------------------------------------
                # North-south derivative.
                # -------------------------------------------------

                dz_dy = np.full_like(
                    z,
                    np.nan,
                    dtype=np.float64,
                )

                valid_y = (
                    np.isfinite(z[:-2, :])
                    & np.isfinite(z[2:, :])
                )

                numerator_y = (
                    z[2:, :]
                    - z[:-2, :]
                )

                denominator_y = (
                    2.0 * block_dy[1:-1, None]
                )

                gradient_y = (
                    numerator_y
                    / denominator_y
                )

                dz_dy[1:-1, :] = np.where(
                    valid_y,
                    gradient_y,
                    np.nan,
                )

                # -------------------------------------------------
                # Slope.
                # -------------------------------------------------

                slope = np.degrees(
                    np.arctan(
                        np.sqrt(
                            dz_dx ** 2
                            + dz_dy ** 2
                        )
                    )
                )

                # -------------------------------------------------
                # Aspect.
                #
                # 0°   = North
                # 90°  = East
                # 180° = South
                # 270° = West
                # -------------------------------------------------

                aspect = np.degrees(
                    np.arctan2(
                        dz_dx,
                        -dz_dy,
                    )
                )

                aspect = (
                    aspect + 360.0
                ) % 360.0

                # Flat terrain has no meaningful aspect.
                flat = (
                    np.isfinite(slope)
                    & (slope < 1e-12)
                )

                aspect[flat] = np.nan

                # -------------------------------------------------
                # Extract the actual output block.
                # -------------------------------------------------

                local_row = row_off - r0
                local_col = col_off - c0

                out_height = min(
                    BLOCK_SIZE,
                    height - row_off,
                )

                out_width = min(
                    BLOCK_SIZE,
                    width - col_off,
                )

                slope_block = slope[
                    local_row:
                    local_row + out_height,
                    local_col:
                    local_col + out_width,
                ]

                aspect_block = aspect[
                    local_row:
                    local_row + out_height,
                    local_col:
                    local_col + out_width,
                ]

                # Convert NaN to NoData.
                slope_block = np.where(
                    np.isfinite(slope_block),
                    slope_block,
                    -9999.0,
                ).astype(np.float32)

                aspect_block = np.where(
                    np.isfinite(aspect_block),
                    aspect_block,
                    -9999.0,
                ).astype(np.float32)

                output_window = Window(
                    col_off,
                    row_off,
                    out_width,
                    out_height,
                )

                slope_dst.write(
                    slope_block,
                    1,
                    window=output_window,
                )

                aspect_dst.write(
                    aspect_block,
                    1,
                    window=output_window,
                )

                processed_blocks += 1

                if (
                    processed_blocks == 1
                    or processed_blocks % 25 == 0
                ):
                    print(
                        f"Processed blocks: "
                        f"{processed_blocks}/"
                        f"{total_blocks}"
                    )

print()
print(f"Created: {SLOPE_OUTPUT}")
print(f"Created: {ASPECT_OUTPUT}")
print("Terrain feature calculation completed.")
