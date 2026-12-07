from pydantic import BaseModel, ConfigDict, Field


class LandslideInput(BaseModel):
    """Input geospatial, terrain, rainfall, and proximity features for prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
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
                    "landcover_class": 40,
                }
            ]
        }
    )

    longitude: float = Field(..., description="Longitude in decimal degrees (Northeast India)")
    latitude: float = Field(..., description="Latitude in decimal degrees (Northeast India)")
    elevation_m: float = Field(..., description="Elevation in meters")
    slope_deg: float = Field(..., description="Terrain slope in degrees")
    aspect_deg: float = Field(..., description="Terrain aspect in degrees (0-360)")

    rainfall_mean: float = Field(..., description="Historical mean rainfall (mm)")
    rainfall_max: float = Field(..., description="Historical maximum rainfall (mm)")
    rainfall_daily: float = Field(..., description="Daily rainfall on target date (mm)")
    rainfall_3day: float = Field(..., description="Cumulative 3-day rainfall (mm)")
    rainfall_7day: float = Field(..., description="Cumulative 7-day rainfall (mm)")
    rainfall_15day: float = Field(..., description="Cumulative 15-day rainfall (mm)")
    rainfall_30day: float = Field(..., description="Cumulative 30-day rainfall (mm)")
    rainfall_max_3day: float = Field(..., description="Maximum 3-day rainfall (mm)")
    rainfall_max_7day: float = Field(..., description="Maximum 7-day rainfall (mm)")
    rainfall_max_30day: float = Field(..., description="Maximum 30-day rainfall (mm)")
    rainfall_intensity: float = Field(..., description="Rainfall intensity metric (mm/day)")
    rainfall_event: int = Field(..., description="Binary rainfall event indicator (0 or 1)")
    rainy_days_7day: float = Field(..., description="Number of rainy days in past 7 days")

    distance_to_road_m: float = Field(..., description="Distance to nearest road in meters")
    distance_to_waterway_m: float = Field(..., description="Distance to nearest waterway in meters")

    landcover_class: int = Field(
        ...,
        description="ESA WorldCover class code: 10, 30, 40, 50, 60, 70, 80, or 100",
    )


class PredictionResponse(BaseModel):
    """Landslide risk prediction output."""

    longitude: float
    latitude: float
    landslide_probability: float
    risk_level: str


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    model_loaded: bool
    boundary_loaded: bool
