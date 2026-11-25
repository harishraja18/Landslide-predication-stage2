from pathlib import Path

import geopandas as gpd
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAINING_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road.csv"
)

WATERWAY_FILE = (
    PROJECT_ROOT
    / "data"
    / "roads"
    / "raw"
    / "north-eastern-zone.gpkg"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "roads"
    / "processed"
    / "NER_training_waterway_features.csv"
)

WATERWAY_LAYER = "gis_osm_waterways_free"


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Loading training locations...")
    df = pd.read_csv(TRAINING_FILE)

    required = {"longitude", "latitude"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Training file is missing columns: {sorted(missing)}"
        )

    # Unique row ID because negative samples have event_id = NaN.
    df["_training_row_id"] = range(len(df))

    points = gpd.GeoDataFrame(
        df[["_training_row_id", "longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(
            df["longitude"],
            df["latitude"],
        ),
        crs="EPSG:4326",
    )

    print("Loading waterways...")
    waterways = gpd.read_file(
        WATERWAY_FILE,
        layer=WATERWAY_LAYER,
        columns=["fclass", "geometry"],
    )

    print(f"Loaded {len(waterways):,} waterway features.")

    print("\nWaterway types:")
    print(waterways["fclass"].value_counts().sort_index().to_string())

    # Use a metric CRS for distance calculations.
    metric_crs = points.estimate_utm_crs()
    print(f"\nUsing metric CRS: {metric_crs}")

    points_metric = points.to_crs(metric_crs)
    waterways_metric = waterways.to_crs(metric_crs)

    print("Calculating nearest-waterway distances...")

    nearest = gpd.sjoin_nearest(
        points_metric[["_training_row_id", "geometry"]],
        waterways_metric[["fclass", "geometry"]],
        how="left",
        distance_col="distance_to_waterway_m",
    )

    # Multiple waterways can be tied at the same minimum distance.
    # Keep one result per individual training point.
    nearest = nearest.drop_duplicates(
        subset="_training_row_id"
    )

    if len(nearest) != len(df):
        raise ValueError(
            f"Expected {len(df)} nearest-waterway results, "
            f"got {len(nearest)}."
        )

    distance_map = nearest.set_index(
        "_training_row_id"
    )["distance_to_waterway_m"]

    type_map = nearest.set_index(
        "_training_row_id"
    )["fclass"]

    result = df.copy()

    result["distance_to_waterway_m"] = (
        result["_training_row_id"].map(distance_map)
    )

    result["nearest_waterway_fclass"] = (
        result["_training_row_id"].map(type_map)
    )

    result = result.drop(
        columns=["_training_row_id"]
    )

    if result["distance_to_waterway_m"].isna().any():
        missing_count = int(
            result["distance_to_waterway_m"].isna().sum()
        )
        raise ValueError(
            f"{missing_count} training samples have no "
            "nearest-waterway distance."
        )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nWaterway predictor created successfully.")
    print(f"Rows: {len(result):,}")
    print(f"Output: {OUTPUT_FILE}")
    print(
        "Distance-to-waterway statistics (m): "
        f"min={result['distance_to_waterway_m'].min():.2f}, "
        f"median={result['distance_to_waterway_m'].median():.2f}, "
        f"mean={result['distance_to_waterway_m'].mean():.2f}, "
        f"max={result['distance_to_waterway_m'].max():.2f}"
    )


if __name__ == "__main__":
    main()
