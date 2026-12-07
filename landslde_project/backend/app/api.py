from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from backend.app.ml.predictor import NER_BOUNDARY, model, predict_landslide_risk
from backend.app.schemas import HealthResponse, LandslideInput, PredictionResponse

app = FastAPI(
    title="Northeast India Landslide Prediction API",
    description=(
        "Interactive Swagger UI for the Northeast India Landslide Prediction XGBoost API.\n\n"
        "### How to test\n"
        "1. Expand **POST /predict** below.\n"
        "2. Click **Try it out** (a valid Northeast India sample payload is pre-filled).\n"
        "3. Click **Execute** to receive `landslide_probability` and `risk_level`.\n\n"
        "**Supported `landcover_class` codes:** `10, 30, 40, 50, 60, 70, 80, 100`.\n"
        "**Risk Levels:** `Low` (<0.30), `Moderate` (0.30-0.60), `High` (0.60-0.80), `Very High` (>=0.80)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "boundary_loaded": len(NER_BOUNDARY) > 0,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict landslide probability and risk level",
)
def predict(data: LandslideInput):
    return predict_landslide_risk(data)
