# Northeast India Landslide Prediction Project

## AI-ready project context

This file is the single-document context guide for this repository. Upload this
file to an AI assistant when you need it to understand the project before
answering questions, changing code, running the pipeline, or extending the
system.

The AI must still inspect the current repository before making changes. Some
datasets and generated artifacts are large, some historical documents describe
earlier project states, and the working tree may contain changes that are not
represented here.

---

## 1. Project identity

| Item | Value |
|---|---|
| Project name | Northeast India Landslide Prediction |
| Repository | `smithlivingstonofficial/SIH-2026` |
| Repository root | `Landslide-predication-stage2/` |
| Main application directory | `landslde_project/` |
| Domain | Geospatial machine learning and landslide-risk inference |
| Study region | Northeast India |
| Main model | XGBoost binary classifier |
| API framework | FastAPI |
| Current maturity | Research prototype / demonstration API |
| Python declaration | Root `pyproject.toml` declares Python `>=3.14` |

The spelling `landslde_project` is part of the existing folder name and must
not be silently changed. The repository contains both a root Python scaffold
and the actual application under `landslde_project/`.

### One-sentence description

The project creates geospatial training samples from historical landslides,
extracts terrain, rainfall, land-cover, road, and waterway predictors, trains
XGBoost models, and serves a landslide probability and risk category through a
FastAPI endpoint.

### Important scope warning

This is not yet a validated real-time early-warning system. The current
training labels are historical landslide/background samples, the negative
locations are synthetic background samples, predictor values must already be
provided to the API, and there is no live weather/GIS ingestion or production
monitoring.

---

## 2. What the system does

### End-to-end data flow

```text
Historical landslide inventory
        +
Northeast India boundary
        |
        v
Clean, filter, and validate event locations
        |
        v
Positive events + sampled background locations
        |
        v
Extract terrain predictors from DEM
Join rainfall features by event date
Extract land-cover class
Compute distances to roads and waterways
        |
        v
Final tabular training dataset
        |
        +--> Train/evaluate XGBoost models
        |        |
        |        +--> JSON model artifacts
        |
        +--> FastAPI inference service
                 |
                 +--> Validate location and land-cover class
                 +--> Build the exact model feature vector
                 +--> Return probability and risk level
```

### Current API behavior

The live API is loaded with:

```text
landslde_project/api.py
    -> backend.app.api:app
        -> backend.app.ml.predictor
```

Implemented endpoints:

- `GET /` returns service metadata and `"status": "running"`.
- `POST /predict` validates an input object and returns a prediction.

The `/health` endpoint is described in older documentation but is currently
commented out in `backend/app/api.py`. Do not claim it is available unless it
is re-enabled.

### Risk thresholds

The API maps the XGBoost positive-class probability to a label:

| Probability | Risk level |
|---:|---|
| `< 0.30` | Low |
| `0.30` to `< 0.60` | Moderate |
| `0.60` to `< 0.80` | High |
| `>= 0.80` | Very High |

These are application thresholds, not calibrated probabilities or official
emergency thresholds.

---

## 3. Repository map

```text
.
├── PROJECT_AI_CONTEXT.md              # This self-contained AI guide
├── README.md                          # Minimal repository-level README
├── main.py                            # Root scaffold; prints a greeting only
├── pyproject.toml                     # Root project metadata/dependencies
├── uv.lock                            # uv dependency lock file
└── landslde_project/                  # Actual landslide application
    ├── README.md                      # User-facing project README
    ├── api.py                         # FastAPI re-export entry point
    ├── requirements.txt               # Pinned project dependencies
    ├── .gitignore
    ├── backend/
    │   └── app/
    │       ├── api.py                 # FastAPI routes and app metadata
    │       ├── config.py              # Artifact paths and feature schema
    │       ├── schemas.py             # Pydantic prediction request schema
    │       └── ml/
    │           └── predictor.py       # Model loading, validation, inference
    ├── data/                          # Source, intermediate, and output data
    ├── scripts/                       # Current preprocessing/training scripts
    ├── archive/
    │   └── legacy_preprocessing/      # Older preparation and inspection scripts
    ├── docs/                          # Startup, handoff, and model notes
    └── NER_Landslide_ML_Complete_Project_Document.md
                                        # Earlier long-form ML documentation
```

Do not treat `.venv/`, `__pycache__/`, compiled files, or downloaded raw data
as application source code.

---

## 4. Application source files

### `landslde_project/api.py`

Re-exports `app` from `backend.app.api`, allowing the service to be started
from the project directory with `uvicorn api:app`.

### `landslde_project/backend/app/api.py`

Creates the FastAPI application:

- Title: `Northeast India Landslide Prediction API`
- Version: `1.0.0`
- `GET /`: service metadata.
- `POST /predict`: delegates to `predict_landslide_risk`.

### `landslde_project/backend/app/schemas.py`

Defines `LandslideInput`, the required request body. Pydantic validates types
and required fields, but the current schema does not enforce physical ranges
such as valid longitude, latitude, slope, rainfall, or distance limits.

### `landslde_project/backend/app/config.py`

Defines:

- `PROJECT_ROOT`: the `landslde_project` directory.
- `BOUNDARY_FILE`:
  `data/boundaries/NER_boundary.gpkg`.
- `MODEL_FILE`:
  `data/landslides/processed/NER_final_xgboost.json`.
- Supported WorldCover-style classes:
  `10, 30, 40, 50, 60, 70, 80, 100`.
- Base model columns and one-hot model columns.

### `landslde_project/backend/app/ml/predictor.py`

At module import time it:

1. Loads the XGBoost model from `MODEL_FILE`.
2. Loads the `NER_boundary` layer from the boundary GeoPackage.

For every prediction it:

1. Checks that the point is covered by the study boundary.
2. Checks that `landcover_class` is one of the supported values.
3. Builds a one-row pandas DataFrame.
4. One-hot encodes land cover and reindexes all expected classes.
5. Calls `model.predict_proba(X)[0, 1]`.
6. Returns coordinates, a probability rounded to six decimal places, and a
   risk label.

Missing or invalid model/boundary files can therefore prevent the API from
starting, because they are loaded during import.

### Root `main.py`

This is not the API launcher. It only prints:

```text
Hello from landslide-predication-stage2!
```

Use `landslde_project/api.py` with Uvicorn for the actual application.

---

## 5. Prediction input and output contract

`POST /predict` requires all of the following JSON fields:

| Field | Meaning | Type |
|---|---|---|
| `longitude` | Point longitude in geographic coordinates | float |
| `latitude` | Point latitude in geographic coordinates | float |
| `elevation_m` | Elevation in metres | float |
| `slope_deg` | Terrain slope in degrees | float |
| `aspect_deg` | Terrain aspect in degrees | float |
| `rainfall_mean` | Mean rainfall feature | float |
| `rainfall_max` | Maximum rainfall feature | float |
| `rainfall_daily` | Daily rainfall | float |
| `rainfall_3day` | Three-day rainfall accumulation | float |
| `rainfall_7day` | Seven-day rainfall accumulation | float |
| `rainfall_15day` | Fifteen-day rainfall accumulation | float |
| `rainfall_30day` | Thirty-day rainfall accumulation | float |
| `rainfall_max_3day` | Maximum three-day rainfall feature | float |
| `rainfall_max_7day` | Maximum seven-day rainfall feature | float |
| `rainfall_max_30day` | Maximum thirty-day rainfall feature | float |
| `rainfall_intensity` | Rainfall intensity feature | float |
| `rainfall_event` | Rainfall event indicator | int |
| `rainy_days_7day` | Number of rainy days in seven days | float |
| `distance_to_road_m` | Distance to nearest road in metres | float |
| `distance_to_waterway_m` | Distance to nearest waterway in metres | float |
| `landcover_class` | ESA WorldCover-style class | int |

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "longitude": 94.2167,
    "latitude": 27.0844,
    "elevation_m": 1248.6,
    "slope_deg": 32.7,
    "aspect_deg": 148.3,
    "rainfall_mean": 8.4,
    "rainfall_max": 86.2,
    "rainfall_daily": 72.5,
    "rainfall_3day": 184.7,
    "rainfall_7day": 326.4,
    "rainfall_15day": 487.8,
    "rainfall_30day": 724.6,
    "rainfall_max_3day": 142.8,
    "rainfall_max_7day": 218.5,
    "rainfall_max_30day": 286.3,
    "rainfall_intensity": 72.5,
    "rainfall_event": 1,
    "rainy_days_7day": 6,
    "distance_to_road_m": 384.7,
    "distance_to_waterway_m": 126.4,
    "landcover_class": 40
  }'
```

Successful response shape:

```json
{
  "longitude": 94.2167,
  "latitude": 27.0844,
  "landslide_probability": 0.534926,
  "risk_level": "Moderate"
}
```

Errors:

- FastAPI/Pydantic returns validation errors for missing or incorrectly typed
  fields.
- The predictor returns HTTP 400 if the coordinate is outside the boundary.
- The predictor returns HTTP 400 for an unsupported land-cover class.

---

## 6. Data and artifact layout

Paths below are relative to `landslde_project/`.

### Boundaries

- `data/boundaries/NER_boundary.gpkg`: main Northeast India study boundary.
- `data/boundaries/gadm41_IND.gpkg`: retained boundary source.
- `data/boundaries/states/*.geojson`: state-level boundaries.

The API expects a layer named `NER_boundary` in the first file. The application
uses longitude/latitude points directly with the loaded boundary, so the
stored boundary must be compatible with geographic WGS84 coordinates.

### Landslide inventory and model artifacts

Typical files under `data/landslides/` include:

- `Global_Landslide_Catalog_Export_rows.csv`: source inventory.
- `India_dataset.gpkg`: geospatial inventory source.
- `Landslides_Atlas_of_India_Updated_25Aug2023.pdf`: reference document.
- `processed/NER_landslides.csv`: cleaned inventory.
- `processed/NER_landslides_2017_positive.csv`: 2017 positive events.
- `processed/NER_training_samples.csv`: positive/background samples.
- `processed/NER_training_terrain_features.csv`: terrain-enriched samples.
- `processed/NER_training_location_dates.csv`: samples joined to dates.
- `processed/NER_training_features.csv`: terrain/rainfall feature table.
- `processed/NER_training_features_landcover.csv`: land-cover-enriched table.
- `processed/NER_training_features_landcover_road_waterway.csv`: final combined
  table used by final model training.
- `processed/NER_baseline_xgboost.json`: baseline model.
- `processed/NER_final_xgboost.json`: model loaded by the API.
- `processed/NER_future_risk_poc.json`: temporal proof-of-concept model.

Not every listed generated file is guaranteed to be present in every checkout;
check the current filesystem before running a later pipeline stage.

### Terrain

Expected files under `data/dem/`:

- `NER_DEM.tif`: clipped elevation raster.
- `NER_slope.tif`: slope raster.
- `NER_aspect.tif`: aspect raster.
- raw SRTM tiles and/or a mosaic, depending on the processing stage.

### Rainfall

- `data/rainfall/raw/imerg_final_daily/`: NASA IMERG daily NetCDF/NC4 data.
- `data/rainfall/processed/NER_daily_rainfall.csv`: daily regional rainfall.
- `data/rainfall/processed/NER_rainfall_features.csv`: rolling and event
  rainfall features.

### Land cover

- `data/landcover/processed/NER_WorldCover_2021.tif`: raster sampled by the
  land-cover extraction script.

### Roads and waterways

- `data/roads/raw/north-eastern-zone.gpkg.zip`: raw road data archive.
- `data/roads/raw/north-eastern-zone.gpkg`: road GeoPackage, when extracted.
- `data/roads/processed/`: road-enriched outputs.
- `data/waterways/`: waterway data and derived outputs, where present.

Large raw data files are inputs, not source code. Do not duplicate or rewrite
them when changing the application.

---

## 7. Current processing scripts

Run these from `landslde_project/`, because most scripts use relative paths.
The exact input artifact must exist before each stage.

### Data preparation

| Script | Responsibility | Main output |
|---|---|---|
| `scripts/create_dem_mosaic.py` | Mosaic DEM tiles | `data/dem/NER_DEM_mosaic.tif` |
| `scripts/clip_dem_to_ner.py` | Clip DEM to study boundary | NER DEM raster |
| `scripts/create_terrain_features.py` | Derive terrain rasters | elevation/slope/aspect rasters |
| `scripts/create_training_samples.py` | Add background points | `NER_training_samples.csv` |
| `scripts/extract_terrain_predictors.py` | Sample DEM rasters at points | `NER_training_terrain_features.csv` |
| `scripts/assign_training_dates.py` | Assign dates to training samples | `NER_training_location_dates.csv` |
| `scripts/create_training_features.py` | Join rainfall features by date | `NER_training_features.csv` |
| `scripts/extract_landcover_predictor.py` | Sample WorldCover raster | land-cover feature CSV |
| `scripts/extract_road_predictor.py` | Compute nearest-road features | road feature CSV |
| `scripts/extract_waterway_predictor.py` | Compute nearest-waterway distance | waterway feature CSV |
| `scripts/create_landcover_road_features.py` | Build land-cover/road features | combined feature CSV |
| `scripts/create_road_matched_dataset.py` | Match positives/background by road distance | matched evaluation dataset |

`create_training_samples.py` uses background points rather than confirmed
non-landslide observations. The negative class therefore represents sampled
background, not a guaranteed absence of landslides.

### Model training

| Script | Purpose |
|---|---|
| `scripts/train_baseline_xgboost.py` | Train a baseline model with core predictors |
| `scripts/train_final_xgboost.py` | Train the final land-cover/road/waterway model |
| `scripts/train_future_risk_poc.py` | Train a chronological future-risk proof of concept |
| `scripts/predict_landslide_risk.py` | Batch-predict a CSV using the final model |
| `scripts/feature_importance_future_risk.py` | Inspect future-risk feature importance |

### Evaluation and ablation

These scripts compare feature groups and possible leakage effects:

- `evaluate_without_coordinates.py`
- `evaluate_landcover_xgboost.py`
- `evaluate_landcover_road_xgboost.py`
- `evaluate_landcover_road_waterway_xgboost.py`
- `evaluate_matched_xgboost.py`
- `evaluate_matched_waterway_xgboost.py`
- `evaluate_spatial_xgboost.py`
- `evaluate_spatial_road_xgboost.py`
- `evaluate_spatial_road_waterway_xgboost.py`

They are experiments and comparison tools, not one unified production
validation command.

---

## 8. Recommended pipeline order

Use this order when rebuilding the project from raw data:

```bash
cd landslde_project

# 1. Prepare/verify boundary and source inventory.
# 2. Prepare DEM mosaic and clipped terrain rasters.
python scripts/create_dem_mosaic.py
python scripts/clip_dem_to_ner.py
python scripts/create_terrain_features.py

# 3. Build samples and extract terrain.
python scripts/create_training_samples.py
python scripts/extract_terrain_predictors.py
python scripts/assign_training_dates.py

# 4. Join rainfall and extract static predictors.
python scripts/create_training_features.py
python scripts/extract_landcover_predictor.py
python scripts/extract_road_predictor.py
python scripts/extract_waterway_predictor.py

# 5. Train and evaluate.
python scripts/train_baseline_xgboost.py
python scripts/train_final_xgboost.py
python scripts/predict_landslide_risk.py
```

The exact order of the land-cover/road/waterway combination step can vary with
the current script inputs. Inspect each script's `INPUT_FILE` and
`OUTPUT_FILE` constants before executing a rebuild.

---

## 9. Model details

The final model is an XGBoost binary classifier. The final training script
uses a configuration documented in the repository that includes approximately:

- 500 estimators
- maximum tree depth 3
- learning rate 0.03
- row subsampling 0.8
- column subsampling 0.9
- `scale_pos_weight=3`
- histogram tree method

The model's base feature columns are:

```text
longitude
latitude
elevation_m
slope_deg
aspect_deg
rainfall_mean
rainfall_max
rainfall_daily
rainfall_3day
rainfall_7day
rainfall_15day
rainfall_30day
rainfall_max_3day
rainfall_max_7day
rainfall_max_30day
rainfall_intensity
rainfall_event
rainy_days_7day
distance_to_road_m
distance_to_waterway_m
```

The API appends one-hot columns:

```text
landcover_class_10
landcover_class_30
landcover_class_40
landcover_class_50
landcover_class_60
landcover_class_70
landcover_class_80
landcover_class_100
```

The API explicitly reindexes columns to this schema. Any training change to
feature order, names, units, or categorical classes must be reflected in
`backend/app/config.py` and the inference code.

Historical documentation describes a temporal proof-of-concept test result of
ROC-AUC `0.9133`, PR-AUC `0.7970`, precision `0.7778`, and recall `0.7000`.
These are documented historical results, not an automated regression guarantee.

---

## 10. Setup and running the API

From the repository root:

```bash
cd landslde_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

With uv:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

Check the service:

```bash
curl http://127.0.0.1:8000/
```

The model and boundary must exist at the paths defined in
`backend/app/config.py` before the API can start.

There is no Docker configuration, CI workflow, deployment manifest, active
health route, structured logging, or automated test suite in the current
project. These must be added deliberately rather than assumed to exist.

---

## 11. Existing documentation and how to use it

- `landslde_project/README.md`: user-facing summary, setup, endpoint example,
  model notes, and limitations.
- `landslde_project/docs/STARTUP.md`: local API startup instructions.
- `landslde_project/docs/landslde_project_handoff.md`: historical handoff,
  earlier progress, decisions, and remaining work.
- `landslde_project/docs/future_risk_model_summary.md`: future-risk proof of
  concept notes and historical metrics.
- `landslde_project/NER_Landslide_ML_Complete_Project_Document.md`: earlier
  long-form ML explanation and dataset discussion.
- `PROJECT_AI_CONTEXT.md`: this consolidated, AI-uploadable context file.

When documents disagree with executable code, prefer the executable code and
current filesystem. Then update this document if the discrepancy is important.

---

## 12. Known limitations and risks

1. The model is historical susceptibility-style prediction, not a validated
   future-event warning model.
2. Background negatives are sampled locations, not confirmed non-events.
3. Coordinates are model features, so spatial leakage and memorization are
   possible.
4. Rainfall is joined by date and may be regional rather than point-local.
5. The API requires precomputed predictors; it does not derive them from a
   coordinate.
6. Probabilities are not calibrated and have no uncertainty interval.
7. The API assumes the boundary CRS is compatible with longitude/latitude.
8. Import-time model/data loading makes startup fragile when artifacts are
   missing or corrupt.
9. Pydantic type validation does not enforce physical input ranges.
10. There is no formal preprocessing manifest to detect feature drift.
11. The documented `/health` endpoint is not currently active.
12. There are no automated tests, production logs, monitoring, or deployment
   configuration.
13. Root `main.py` is unrelated to API execution.
14. Root `pyproject.toml` declares Python `>=3.14`, while an older startup
   document says Python 3.10+; verify compatibility before standardizing the
   environment.
15. Raw data and generated artifacts may be absent, ignored, or too large for a
   normal source checkout.

Do not present the system as an official warning service or claim that a risk
label guarantees an event.

---

## 13. Instructions for an AI working on this repository

When given a task, an AI should:

1. Read this file, then inspect the current files relevant to the request.
2. Treat `landslde_project/` as the actual application directory.
3. Preserve the existing `landslde_project` spelling and relative data paths.
4. Check whether required data/model artifacts exist before running a script.
5. Run preprocessing scripts from `landslde_project/`, not the repository root.
6. Preserve the model feature order and one-hot land-cover schema.
7. Distinguish historical susceptibility from future forecasting.
8. Avoid assuming that a documented file or metric is still present or current.
9. Do not edit or regenerate large raw datasets unless explicitly requested.
10. Make focused changes and update directly related documentation.
11. Validate changes with the smallest relevant command or endpoint test.
12. Report missing artifacts, stale documentation, and unsupported assumptions
    explicitly instead of silently inventing defaults.

For implementation work, first identify whether the requested change belongs
to:

- API behavior: `backend/app/api.py`, `schemas.py`, or `ml/predictor.py`.
- Model feature/path configuration: `backend/app/config.py`.
- Data preparation: `scripts/`.
- Historical/experimental preprocessing: `archive/legacy_preprocessing/`.
- User instructions: `README.md` or `docs/`.

---

## 14. Suggested next improvements

In a sensible order:

1. Add automated tests for schema validation, boundary validation, feature
   construction, risk thresholds, and a mocked prediction.
2. Re-enable and test a real `/health` endpoint.
3. Add explicit input range validation and clear units.
4. Store a versioned preprocessing/feature manifest with each model.
5. Add a reproducible spatial and temporal validation protocol.
6. Build a true future-event target with time-aware labels.
7. Add localized/live rainfall and environmental data ingestion.
8. Add calibrated probabilities, uncertainty reporting, and threshold review.
9. Add structured logging and model/data monitoring.
10. Add deployment configuration only after the data and validation design is
    suitable for operational use.

---

## 15. AI handoff prompt

The following prompt can be copied with this file when starting work in a new
AI session:

> You are working on the Northeast India Landslide Prediction repository.
> Read `PROJECT_AI_CONTEXT.md` completely before acting. Inspect the current
> repository and verify paths/artifacts before relying on historical notes.
> The actual application is under `landslde_project/`; the root `main.py` is
> only a placeholder. Preserve the existing feature schema, relative data
> paths, and `landslde_project` spelling. Treat this as a research prototype,
> not a production early-warning system. For code changes, make surgical
> updates, preserve existing behavior unless the request explicitly changes
> it, update related documentation, and run the smallest relevant validation.

