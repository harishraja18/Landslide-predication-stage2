# Local startup guide

This guide explains how to run the landslide prediction API locally.

## Prerequisites

- Python 3.10+
- `pip` or `uv`
- access to the repository files

## 1) Create the environment

```bash
cd landslde_project
python3 -m venv .venv
source .venv/bin/activate
```

or with uv:

```bash
cd landslde_project
uv venv
source .venv/bin/activate
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

or:

```bash
uv pip install -r requirements.txt
```

## 3) Start the API

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

or:

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

## 4) Check the service

Open in a browser:

```text
http://127.0.0.1:8000/
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction check:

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

Expected result:

```json
{
  "longitude": 94.2167,
  "latitude": 27.0844,
  "landslide_probability": 0.534926,
  "risk_level": "Moderate"
}
```

## Common issues

### Port already in use

```bash
lsof -i :8000
kill -9 <PID>
```

### Missing dependencies

```bash
pip install -r requirements.txt
```

### Model not found

Check that `data/landslides/processed/NER_final_xgboost.json` exists.

## Production note

This project is a research-grade prototype. For a serious production deployment, add:

- CI validation
- environment-based config
- stronger monitoring/logging
- future-event forecasting dataset and model pipeline
- infrastructure deployment configuration
