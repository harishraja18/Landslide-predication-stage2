from pathlib import Path

import geopandas as gpd
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAINING_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover.csv"
)

ROAD_FILE = (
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
    / "NER_training_road_features.csv"
)

ROAD_LAYER = "gis_osm_roads_free"


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Loading training locations...")
    df = pd.read_csv(TRAINING_FILE)

    required = {"longitude", "latitude"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Training file is missing columns: {sorted(missing)}")

    # Unique row ID for every training sample.
    # This is essential because negative samples have event_id = NaN.
    df["_training_row_id"] = range(len(df))

    points = gpd.GeoDataFrame(
        df[["_training_row_id", "longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )

    print("Loading road network...")
    roads = gpd.read_file(
        ROAD_FILE,
        layer=ROAD_LAYER,
        columns=["fclass", "geometry"],
    )

    print(f"Loaded {len(roads):,} road features.")

    # Use a metric CRS for distance calculations.
    metric_crs = points.estimate_utm_crs()
    print(f"Using metric CRS: {metric_crs}")

    points_metric = points.to_crs(metric_crs)
    roads_metric = roads.to_crs(metric_crs)

    print("Calculating nearest-road distances...")

    nearest = gpd.sjoin_nearest(
        points_metric[["_training_row_id", "geometry"]],
        roads_metric[["fclass", "geometry"]],
        how="left",
        distance_col="distance_to_road_m",
    )

    # A point can match multiple roads at exactly the same minimum distance.
    # Keep one match for each individual training point.
    nearest = nearest.drop_duplicates(subset="_training_row_id")

    if len(nearest) != len(df):
        raise ValueError(
            f"Expected {len(df)} nearest-road results, got {len(nearest)}."
        )

    distance_map = nearest.set_index("_training_row_id")["distance_to_road_m"]
    road_type_map = nearest.set_index("_training_row_id")["fclass"]

    result = df.copy()

    result["distance_to_road_m"] = result["_training_row_id"].map(distance_map)
    result["nearest_road_fclass"] = result["_training_row_id"].map(road_type_map)

    result = result.drop(columns=["_training_row_id"])

    if result["distance_to_road_m"].isna().any():
        missing_count = int(result["distance_to_road_m"].isna().sum())
        raise ValueError(
            f"{missing_count} training samples have no nearest-road distance."
        )

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nRoad predictor created successfully.")
    print(f"Rows: {len(result):,}")
    print(f"Output: {OUTPUT_FILE}")
    print(
        "Distance-to-road statistics (m): "
        f"min={result['distance_to_road_m'].min():.2f}, "
        f"median={result['distance_to_road_m'].median():.2f}, "
        f"mean={result['distance_to_road_m'].mean():.2f}, "
        f"max={result['distance_to_road_m'].max():.2f}"
    )


if __name__ == "__main__":
    main()
