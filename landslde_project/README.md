# Northeast India Landslide Prediction Model

A geospatial landslide risk prediction project for the Northeast India study area. The current repository contains a trained XGBoost model, a FastAPI inference service, and the supporting data pipeline used for historical susceptibility analysis.

## Project status

This project is a working research prototype and model validation pipeline, not a full operational early-warning system. It is suitable for:

- local model testing
- internal evaluation and demos
- API-based risk inference for known geospatial inputs
- extension toward stronger future-risk forecasting workflows

It is not a fully production-grade operational forecasting system because the current data and labels are best suited to historical susceptibility-style prediction rather than strict event forecasting.

## What is included

- trained model artifact: `data/landslides/processed/NER_final_xgboost.json`
- API layer: `api.py`
- modular backend app: `backend/app/`
- geospatial and rainfall data: `data/`
- supporting scripts: `scripts/`
- archived legacy preprocessing files: `archive/legacy_preprocessing/`

## Repository structure

```text
landslde_project/
├── api.py
├── backend/
│   └── app/
├── data/
├── scripts/
├── docs/
├── archive/
├── README.md
├── requirements.txt
├── .gitignore
└── .env.example
```

## Local setup

### 1) Clone the repository

```bash
git clone <your-repository-url>
cd landslde_project
```

### 2) Create a virtual environment

Using `uv` (recommended):

```bash
uv venv
source .venv/bin/activate
```

Or using standard Python:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

If you prefer `uv`:

```bash
uv pip install -r requirements.txt
```

## Run the API locally

From the project root:

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

If using a standard virtual environment:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

The app exposes:

- `GET /` health and metadata
- `GET /health` status check
- `POST /predict` landslide probability prediction

## Example prediction request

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

Example output:

```json
{
  "longitude": 94.2167,
  "latitude": 27.0844,
  "landslide_probability": 0.534926,
  "risk_level": "Moderate"
}
```

## Model and data notes

- Model type: XGBoost classifier
- Study region: Northeast India boundary validation
- Supported land cover classes: 10, 30, 40, 50, 60, 70, 80, 100
- The prediction service validates that the point lies inside the study area and that the land cover class is supported.
- This is a prototype risk model and should be used with caution for operational decision-making.

## Recommended next improvements

1. Add a true future-event target with time-based labels.
2. Add a proper training pipeline test suite.
3. Separate historical susceptibility modeling from future-risk forecasting.
4. Add CI checks and deployment configuration.
5. Add monitoring, logging, and environment-based config for production deployment.

## License

Add your license here before publishing to GitHub.

## Notes for GitHub publishing

Before pushing to GitHub:

- add your remote repository
- confirm the model artifact is included if required
- review `data/` and archive contents to decide what should remain public or private
- ensure `.gitignore` excludes local virtual environment and OS metadata files
