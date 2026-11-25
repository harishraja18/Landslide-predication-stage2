from pydantic import BaseModel


class LandslideInput(BaseModel):
    longitude: float
    latitude: float
    elevation_m: float
    slope_deg: float
    aspect_deg: float

    rainfall_mean: float
    rainfall_max: float
    rainfall_daily: float
    rainfall_3day: float
    rainfall_7day: float
    rainfall_15day: float
    rainfall_30day: float
    rainfall_max_3day: float
    rainfall_max_7day: float
    rainfall_max_30day: float
    rainfall_intensity: float
    rainfall_event: int
    rainy_days_7day: float

    distance_to_road_m: float
    distance_to_waterway_m: float

    landcover_class: int
