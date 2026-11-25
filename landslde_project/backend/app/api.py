from fastapi import FastAPI

from backend.app.ml.predictor import predict_landslide_risk
from backend.app.schemas import LandslideInput

app = FastAPI(
    title="Northeast India Landslide Prediction API",
    description="ML API for landslide risk prediction",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Northeast India Landslide Prediction API",
        "status": "running",
    }


# @app.get("/health")
# def health():
#     return {"status": "healthy"}


@app.post("/predict")
def predict(data: LandslideInput):
    return predict_landslide_risk(data)
