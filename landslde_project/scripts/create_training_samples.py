import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# -----------------------------
# Configuration
# -----------------------------
POSITIVE_FILE = "data/landslides/processed/NER_landslides_2017_positive.csv"
BOUNDARY_FILE = "data/boundaries/NER_boundary.gpkg"
OUTPUT_FILE = "data/landslides/processed/NER_training_samples.csv"

NEGATIVES_PER_POSITIVE = 3
MIN_DISTANCE_M = 1000
RANDOM_SEED = 42

# -----------------------------
# Load positive landslides
# -----------------------------
positives = pd.read_csv(POSITIVE_FILE)

positive_points = gpd.GeoDataFrame(
    positives,
    geometry=gpd.points_from_xy(
        positives["longitude"],
        positives["latitude"],
    ),
    crs="EPSG:4326",
).to_crs("EPSG:32646")

# -----------------------------
# Load NER boundary
# -----------------------------
boundary = (
    gpd.read_file(BOUNDARY_FILE, layer="NER_boundary")
    .to_crs("EPSG:32646")
)

ner_polygon = boundary.geometry.union_all()

# -----------------------------
# Generate background points
# -----------------------------
target_negatives = len(positive_points) * NEGATIVES_PER_POSITIVE

minx, miny, maxx, maxy = ner_polygon.bounds

rng = np.random.default_rng(RANDOM_SEED)

selected = []
positive_union = positive_points.geometry.buffer(MIN_DISTANCE_M).union_all()

# Generate candidates in batches
while len(selected) < target_negatives:
    n_candidates = max(5000, (target_negatives - len(selected)) * 20)

    xs = rng.uniform(minx, maxx, n_candidates)
    ys = rng.uniform(miny, maxy, n_candidates)

    candidates = gpd.GeoSeries(
        [Point(x, y) for x, y in zip(xs, ys)],
        crs="EPSG:32646",
    )

    # Keep only points inside NER
    candidates = candidates[candidates.within(ner_polygon)]

    # Remove candidates too close to any positive
    candidates = candidates[~candidates.within(positive_union)]

    selected.extend(candidates.tolist())

    if len(selected) > target_negatives:
        selected = selected[:target_negatives]

negatives = gpd.GeoDataFrame(
    geometry=selected,
    crs="EPSG:32646",
)

# -----------------------------
# Convert negatives to WGS84
# -----------------------------
negatives = negatives.to_crs("EPSG:4326")

negative_df = pd.DataFrame(
    {
        "event_id": pd.NA,
        "event_date": pd.NaT,
        "longitude": negatives.geometry.x,
        "latitude": negatives.geometry.y,
        "y": 0,
    }
)

# -----------------------------
# Prepare positives
# -----------------------------
positive_df = positives[
    ["event_id", "event_date", "longitude", "latitude"]
].copy()

positive_df["y"] = 1

# -----------------------------
# Combine
# -----------------------------
training_samples = pd.concat(
    [positive_df, negative_df],
    ignore_index=True,
)

training_samples.to_csv(
    OUTPUT_FILE,
    index=False,
)

# -----------------------------
# Validation
# -----------------------------
check = gpd.GeoDataFrame(
    training_samples,
    geometry=gpd.points_from_xy(
        training_samples["longitude"],
        training_samples["latitude"],
    ),
    crs="EPSG:4326",
)

boundary_wgs84 = boundary.to_crs("EPSG:4326")
inside = check.geometry.within(boundary_wgs84.geometry.union_all())

print("Training samples created")
print("-----------------------")
print("Output:", OUTPUT_FILE)
print("Total samples:", len(check))
print("Positive samples:", int((check["y"] == 1).sum()))
print("Negative samples:", int((check["y"] == 0).sum()))
print("Inside NER:", int(inside.sum()))
print("Outside NER:", int((~inside).sum()))
print("Random seed:", RANDOM_SEED)
print("Minimum positive-buffer distance:", MIN_DISTANCE_M, "m")
