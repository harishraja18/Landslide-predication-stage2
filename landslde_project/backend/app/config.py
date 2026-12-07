from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "model_artifacts"

_ARTIFACTS_BOUNDARY = ARTIFACTS_DIR / "NER_boundary.gpkg"
_DATA_BOUNDARY = PROJECT_ROOT / "data" / "boundaries" / "NER_boundary.gpkg"
BOUNDARY_FILE = _ARTIFACTS_BOUNDARY if _ARTIFACTS_BOUNDARY.exists() else _DATA_BOUNDARY

_ARTIFACTS_MODEL = ARTIFACTS_DIR / "NER_final_xgboost.json"
_DATA_MODEL = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_final_xgboost.json"
)
MODEL_FILE = _ARTIFACTS_MODEL if _ARTIFACTS_MODEL.exists() else _DATA_MODEL

LANDCOVER_CLASSES = [10, 30, 40, 50, 60, 70, 80, 100]

FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "rainfall_mean",
    "rainfall_max",
    "rainfall_daily",
    "rainfall_3day",
    "rainfall_7day",
    "rainfall_15day",
    "rainfall_30day",
    "rainfall_max_3day",
    "rainfall_max_7day",
    "rainfall_max_30day",
    "rainfall_intensity",
    "rainfall_event",
    "rainy_days_7day",
    "distance_to_road_m",
    "distance_to_waterway_m",
]

MODEL_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    f"landcover_class_{value}" for value in LANDCOVER_CLASSES
]
