#!/usr/bin/env python3

from pathlib import Path
import re

import geopandas as gpd
import xarray as xr
import pandas as pd
from tqdm import tqdm


PROJECT_FOLDER = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

RAINFALL_DIR = (
    PROJECT_FOLDER / "data/rainfall/raw/imerg_final_daily"
)

BOUNDARY_FILE = (
    PROJECT_FOLDER / "data/rainfall/processed/NER_rainfall_boundary.gpkg"
)

OUTPUT_FILE = (
    PROJECT_FOLDER / "data/rainfall/processed/NER_daily_rainfall.csv"
)


def get_variable_name(dataset):
    """
    Find the rainfall variable in the IMERG NetCDF file.
    """

    possible_names = [
        "precipitation",
        "precipitationCal",
        "precipitationUncal",
        "HQprecipitation",
    ]

    for name in possible_names:
        if name in dataset.data_vars:
            return name

    print("Available variables:")

    for name in dataset.data_vars:
        print(" -", name)

    raise ValueError(
        "Rainfall variable not found in the NetCDF file."
    )


def get_coordinate_names(dataset):
    """
    Detect latitude and longitude coordinate names.
    """

    latitude_names = [
        "lat",
        "latitude",
        "Latitude",
    ]

    longitude_names = [
        "lon",
        "longitude",
        "Longitude",
    ]

    lat_name = None
    lon_name = None

    for name in latitude_names:
        if name in dataset.coords:
            lat_name = name
            break

    for name in longitude_names:
        if name in dataset.coords:
            lon_name = name
            break

    if lat_name is None or lon_name is None:
        raise ValueError(
            "Latitude or longitude coordinates were not found."
        )

    return lat_name, lon_name


def extract_date_from_filename(filename):
    """
    Extract YYYYMMDD from an IMERG filename.

    Example:
    3B-DAY.MS.MRG.3IMERG.20171231-S000000-E235959.V07B.nc4

    Returns:
    2017-12-31
    """

    match = re.search(
        r"\.(\d{8})-",
        filename
    )

    if match is None:
        raise ValueError(
            f"Could not extract date from filename: {filename}"
        )

    return pd.to_datetime(
        match.group(1),
        format="%Y%m%d"
    )


def main():

    print("=" * 60)
    print("RAINFALL PREPROCESSING")
    print("=" * 60)

    # --------------------------------------------------
    # Load Northeast India boundary
    # --------------------------------------------------

    print("\nReading rainfall boundary...")

    boundary_gdf = gpd.read_file(
        BOUNDARY_FILE,
        layer="NER_boundary"
    )

    boundary_gdf = boundary_gdf.to_crs("EPSG:4326")

    min_lon, min_lat, max_lon, max_lat = (
        boundary_gdf.total_bounds
    )

    print("\nBoundary bounds:")
    print("Longitude:", min_lon, "to", max_lon)
    print("Latitude:", min_lat, "to", max_lat)

    # --------------------------------------------------
    # Find NetCDF files
    # --------------------------------------------------

    nc_files = sorted(
        RAINFALL_DIR.glob("*.nc4")
    )

    print(f"\nFound {len(nc_files)} rainfall files.")

    if len(nc_files) == 0:
        raise FileNotFoundError(
            "No .nc4 rainfall files found."
        )

    results = []

    # --------------------------------------------------
    # Process files one by one
    # --------------------------------------------------

    for nc_file in tqdm(
        nc_files,
        desc="Processing rainfall files",
        unit="file"
    ):

        try:

            with xr.open_dataset(
                nc_file,
                engine="netcdf4"
            ) as ds:

                # Identify rainfall variable
                rainfall_var = get_variable_name(ds)

                # Identify coordinates
                lat_name, lon_name = get_coordinate_names(ds)

                rainfall = ds[rainfall_var]

                # Select Northeast India bounding box
                rainfall_subset = rainfall.sel(
                    {
                        lat_name: slice(min_lat, max_lat),
                        lon_name: slice(min_lon, max_lon),
                    }
                )

                # If latitude is descending, reverse selection
                if rainfall_subset.sizes.get(lat_name, 0) == 0:

                    rainfall_subset = rainfall.sel(
                        {
                            lat_name: slice(max_lat, min_lat),
                            lon_name: slice(min_lon, max_lon),
                        }
                    )

                # Check that data exists inside the boundary
                if rainfall_subset.size == 0:
                    raise ValueError(
                        "No rainfall grid cells found inside boundary."
                    )

                # Calculate mean rainfall
                mean_rainfall = float(
                    rainfall_subset.mean(
                        skipna=True
                    ).values
                )

                # Calculate maximum rainfall
                max_rainfall = float(
                    rainfall_subset.max(
                        skipna=True
                    ).values
                )

                # Extract date from filename
                date = extract_date_from_filename(
                    nc_file.name
                )

                results.append(
                    {
                        "date": date,
                        "rainfall_mean": mean_rainfall,
                        "rainfall_max": max_rainfall,
                        "source_file": nc_file.name,
                    }
                )

        except Exception as error:

            print(
                f"\nError processing {nc_file.name}: {error}"
            )

    # --------------------------------------------------
    # Check processing results
    # --------------------------------------------------

    if len(results) == 0:
        raise RuntimeError(
            "No rainfall data was processed successfully."
        )

    # --------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------

    rainfall_df = pd.DataFrame(results)

    rainfall_df = rainfall_df.sort_values(
        "date"
    ).reset_index(drop=True)

    # Remove duplicate dates, if any
    rainfall_df = rainfall_df.drop_duplicates(
        subset=["date"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Save CSV
    # --------------------------------------------------

    rainfall_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("RAINFALL PREPROCESSING COMPLETE")
    print("=" * 60)

    print(f"Processed records: {len(rainfall_df)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nFirst five records:")
    print(rainfall_df.head())

    print("\nLast five records:")
    print(rainfall_df.tail())


if __name__ == "__main__":
    main()