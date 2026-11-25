from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LANDCOVER_FILE = (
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
    / "processed"
    / "NER_training_road_features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road.csv"
)


def main():
    landcover = pd.read_csv(LANDCOVER_FILE)
    roads = pd.read_csv(ROAD_FILE)

    if len(landcover) != len(roads):
        raise ValueError(
            f"Row count mismatch: landcover={len(landcover)}, roads={len(roads)}"
        )

    required = {"longitude", "latitude", "distance_to_road_m"}
    missing = required - set(roads.columns)

    if missing:
        raise ValueError(f"Road file missing columns: {sorted(missing)}")

    # Verify the two files refer to the same training samples
    coord_match = (
        landcover["longitude"].equals(roads["longitude"])
        and landcover["latitude"].equals(roads["latitude"])
    )

    if not coord_match:
        raise ValueError(
            "Training coordinates do not match between land-cover and road files."
        )

    result = landcover.copy()

    result["distance_to_road_m"] = roads["distance_to_road_m"]
    result["nearest_road_fclass"] = roads["nearest_road_fclass"]

    if result["distance_to_road_m"].isna().any():
        raise ValueError("Missing distance_to_road_m values found.")

    result.to_csv(OUTPUT_FILE, index=False)

    print("Combined training dataset created.")
    print(f"Rows: {len(result):,}")
    print(f"Columns: {len(result.columns):,}")
    print(f"Output: {OUTPUT_FILE}")
    print(
        "Distance-to-road range: "
        f"{result['distance_to_road_m'].min():.2f}–"
        f"{result['distance_to_road_m'].max():.2f} m"
    )


if __name__ == "__main__":
    main()
