# Northeast India Landslide Prediction — Complete ML Project Document

## Executive summary

This document consolidates the ML work completed for the Northeast India landslide-risk project.

**Current role/scope:** the ML prediction engine only. The surrounding mobile/web app, chatbot, GIS dashboard, GPS interface, photo/video module, and alert/notification system are separate components.

**Core idea:**

`historical landslides + environmental/geospatial predictors → XGBoost → landslide-risk probability`

The current prototype uses:
- 87 recorded 2017 landslide locations inside the Northeast India study boundary;
- 261 sampled background locations;
- terrain: elevation, slope, aspect;
- rainfall-derived features;
- ESA WorldCover 2021 land cover;
- distance to roads;
- distance to waterways;
- latitude and longitude.

The final prototype is a **working ML proof of concept**, not yet a fully operational early-warning system.

---

# 1. How the complete project works

## End-to-end flow

```text
Historical landslide inventory
            +
Study-area boundary
            |
            v
Positive landslide locations
            +
Background locations
            |
            v
Feature extraction
  ├─ elevation
  ├─ slope
  ├─ aspect
  ├─ rainfall windows
  ├─ land cover
  ├─ distance to road
  ├─ distance to waterway
  └─ latitude / longitude
            |
            v
      Training dataset
            |
            v
         XGBoost
            |
            v
     Validation/testing
  ├─ temporal validation
  ├─ spatial validation
  └─ matched-background checks
            |
            v
       Saved model
            |
            v
New location + new conditions
            |
            v
    Landslide probability
            |
            v
 Low / Moderate / High / Very High
```

The key distinction is that the **future landslide label is not an input at prediction time**. Historical events are labels used during training; future conditions are what the trained model evaluates.

---

# 2. Project objective

The objective is to estimate landslide risk for locations in Northeast India from environmental and geospatial conditions.

A good one-sentence explanation is:

> We developed an XGBoost-based landslide-risk prediction prototype that learns relationships between historical landslide occurrences and environmental/geospatial conditions, then estimates risk for new conditions.

---

# 3. Current ML scope

### Included

- Northeast India study boundary
- historical landslide processing
- background sampling
- DEM processing
- terrain feature extraction
- rainfall feature engineering
- land-cover extraction
- road-distance extraction
- waterway-distance extraction
- XGBoost training
- temporal validation
- spatial validation
- matched-background robustness checks
- saved model
- prediction script
- FastAPI prediction endpoint

### Not currently part of the ML engine

- mobile application
- web dashboard
- chatbot
- SMS/WhatsApp alerts
- citizen photo/video classifier
- live GPS application
- operational notification infrastructure
- live satellite pipeline
- live soil-moisture ingestion
- fully automated real-time weather ingestion

---

# 4. Study area

Boundary file:

```text
data/boundaries/NER_boundary.gpkg
```

CRS:

```text
EPSG:4326
```

Approximate bounds:

```text
Longitude: 88.01697 to 97.41516
Latitude: 21.94623 to 29.46334
```

The current model is intended for this defined Northeast India study region. It should not automatically be assumed valid outside it.

---

# 5. Historical landslide inventory

Important source/processed files:

```text
data/landslides/Global_Landslide_Catalog_Export_rows.csv
data/landslides/India_dataset.gpkg
data/landslides/Landslides_Atlas_of_India_Updated_25Aug2023.pdf
data/landslides/processed/NER_landslides.csv
data/landslides/processed/NER_landslides_boundary_filtered.csv
```

The processed inventory initially contained 663 records. Spatial filtering to the Northeast boundary gave:

```text
464 events inside the study boundary
```

The boundary-filtered inventory has no duplicate IDs and no missing coordinates.

Year counts:

| Year | Events |
|---|---:|
| 2007 | 28 |
| 2008 | 13 |
| 2009 | 11 |
| 2010 | 79 |
| 2011 | 36 |
| 2012 | 26 |
| 2013 | 50 |
| 2014 | 26 |
| 2015 | 67 |
| 2016 | 41 |
| 2017 | 87 |
| **Total** | **464** |

---

# 6. Why the current prototype uses 2017

The current prototype focuses on 2017.

There were 120 original 2017 records:

```text
87 inside the Northeast boundary
33 outside
```

Only the 87 inside the study boundary were used as positive samples.

They contain:
- 87 unique coordinates;
- 41 unique event dates;
- dates from 2017-02-15 to 2017-07-12.

### Correct way to describe this

> The current model is a 2017 prototype using 87 in-boundary recorded landslide events. Multi-year historical training is a future expansion.

Do **not** say that the current final model was trained on all 2007–2017 events.

A 2007–2016 IMERG download was started but stopped because of its large size/time requirement, so those downloaded years are not part of the current final training model.

---

# 7. Positive and background samples

Positive class:

```text
87 recorded landslide locations
y = 1
```

Background class:

```text
261 sampled background locations
y = 0
```

Total:

```text
348 samples
```

Ratio:

```text
3 background : 1 positive
```

Background locations were generated inside the Northeast boundary with a 1 km exclusion around positive locations.

### Critical interpretation

`y=0` does **not** mean a location is proven safe.

It means:

> no recorded landslide was available at that sampled background location for the training construction.

Landslide inventories can have reporting and accessibility bias.

---

# 8. Why only 348 samples?

The Northeast region is very large. Creating a complete 1-km grid would produce a very large number of candidate locations.

For the current proof of concept, we used:

```text
87 positives + 261 backgrounds = 348 samples
```

This is a prototype sampling strategy, not a claim that 348 locations represent every possible environmental condition in Northeast India.

---

# 9. Event-date assignment

The project created:

```text
NER_training_location_dates.csv
```

Each positive event was paired with three unique background locations at the same event timestamp.

This allows the background samples to receive the rainfall conditions associated with the corresponding event date.

---

# 10. DEM and terrain features

SRTM 1 Arc-Second Global data was used.

There are 90 raw SRTM tiles.

Processed files:

```text
data/dem/NER_DEM_mosaic.tif
data/dem/NER_DEM.tif
data/dem/NER_slope.tif
data/dem/NER_aspect.tif
```

Predictors:

```text
elevation_m
slope_deg
aspect_deg
```

### Missing terrain values

Some points fall over genuine SRTM source-data gaps.

Observed missing values:
- elevation: 15
- slope: 16
- aspect: 23

There were 23 samples with terrain gaps, including 1 positive and 22 negatives.

The source gap was verified in the DEM mosaic. Values were not invented.

XGBoost can handle missing numeric values.

---

# 11. Rainfall

Current rainfall source:

**NASA GPM IMERG Final Daily v07**

Current prototype period:

```text
2017-01-01 to 2017-12-31
```

365 daily files were processed.

Important outputs:

```text
data/rainfall/processed/NER_daily_rainfall.csv
data/rainfall/processed/NER_rainfall_features.csv
```

Rainfall predictors include:

```text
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
```

### Why multiple windows?

They provide different temporal context:

```text
daily       = immediate rainfall
3-day       = short accumulation
7-day       = recent wetness
15-day      = intermediate antecedent rainfall
30-day      = longer antecedent rainfall
```

### Important limitation

The current rainfall features are spatially aggregated over the regional bounding box.

Therefore multiple locations can receive the same rainfall features on a given date.

For a true operational system, rainfall should become spatially resolved and preferably current/forecast-based.

---

# 12. Land cover

The project uses:

**ESA WorldCover 2021 v200**, approximately 10 m resolution.

Processed raster:

```text
data/landcover/processed/NER_WorldCover_2021.tif
```

At the 348 training locations, the observed classes were:

| Class | Meaning | Count |
|---:|---|---:|
| 10 | Tree cover | 249 |
| 30 | Grassland | 27 |
| 40 | Cropland | 42 |
| 50 | Built-up | 15 |
| 60 | Bare/sparse vegetation | 5 |
| 70 | Snow/ice | 2 |
| 80 | Permanent water | 7 |
| 100 | Moss/lichen | 1 |

Other WorldCover classes exist in the raster, but classes such as 20 and 90 were not represented at the selected 348 training points.

## Important answer if someone asks:

> We did not arbitrarily decide that only those land-cover types matter. We extracted the WorldCover category at each of our 348 selected training locations. Those eight classes were the classes actually represented in those samples. Classes not represented in the training sample were not learned as separate model categories.

If asked why:

> This is a limitation of the current sampling design. The prototype did not contain every WorldCover class, so expanding the training sample is a future improvement.

Do not say the other land-cover classes are unimportant.

### Temporal limitation

WorldCover is from 2021 while the prototype events are from 2017.

Therefore it is best described as a static spatial susceptibility proxy, not exact 2017 land cover.

---

# 13. Roads

Road data:

```text
data/roads/raw/north-eastern-zone.gpkg
```

from a Geofabrik OpenStreetMap extract.

The model derives:

```text
distance_to_road_m
```

This is distance from a sample point to the nearest mapped road.

Road proximity can represent terrain modification/accessibility, but it can also reflect reporting bias because landslides near roads may be easier to observe and record.

Therefore:

> Road importance is predictive association, not proof that roads cause landslides.

---

# 14. Waterways

Waterway layer:

```text
gis_osm_waterways_free
```

Used types include:

- canal
- drain
- river
- stream

Predictor:

```text
distance_to_waterway_m
```

It provides additional drainage/water-related spatial information.

Again, this is a predictor, not a causal conclusion.

---

# 15. Combined final training dataset

Main final dataset:

```text
data/landslides/processed/NER_training_features_landcover_road_waterway.csv
```

Size:

```text
348 rows
87 positive
261 negative
```

The final model has 28 features after one-hot encoding the observed land-cover classes.

---

# 16. Final model features

Base features:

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

Land-cover dummy features:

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

---

# 17. Baseline model

The baseline used terrain + rainfall + coordinates.

Temporal validation:

```text
ROC-AUC = 0.7750
PR-AUC  = 0.5614
```

At threshold 0.5:

```text
Precision = 0.4615
Recall    = 0.6000
```

Confusion matrix:

```text
[[46, 14],
 [ 8, 12]]
```

This demonstrated useful predictive signal in the basic dataset.

---

# 18. Coordinate-ablation experiment

Removing latitude and longitude gave approximately:

```text
ROC-AUC = 0.6192
PR-AUC  = 0.3734
```

This shows that geographic location contains substantial predictive information in the current dataset.

It also warns us that coordinates may be acting as proxies for unmodeled spatial factors.

Therefore spatial validation is essential.

---

# 19. Land-cover model

Adding land cover produced:

```text
ROC-AUC = 0.7950
PR-AUC  = 0.6200
```

Compared with the baseline:

```text
ROC-AUC: +0.0200
PR-AUC:  +0.0586
```

This is an observed prototype improvement, not causal proof.

---

# 20. Road-enhanced model

Adding road distance produced:

```text
Temporal ROC-AUC = 0.8942
Temporal PR-AUC  = 0.7740
```

Spatial mean:

```text
ROC-AUC = 0.8464
PR-AUC  = 0.7247
```

A matched-background check produced:

```text
ROC-AUC = 0.8208
PR-AUC  = 0.7130
```

The lower matched result is a reason to treat the large road-related improvement cautiously.

---

# 21. Waterway-enhanced/final model

Adding waterway distance produced:

```text
Temporal ROC-AUC = 0.8917
Temporal PR-AUC  = 0.7836
```

Spatial mean:

```text
ROC-AUC = 0.8674
PR-AUC  = 0.7357
```

Matched-background:

```text
ROC-AUC = 0.8354
PR-AUC  = 0.7834
```

Current final model:

```text
terrain
+ rainfall
+ land cover
+ road distance
+ waterway distance
+ latitude/longitude
→ XGBoost
```

---

# 22. What ROC-AUC and PR-AUC mean

### ROC-AUC

Measures how well the model ranks positive cases above negative cases across classification thresholds.

It is not accuracy.

### PR-AUC

Summarizes precision-recall behavior and is particularly useful when the positive class is less frequent than the background class.

### Never say:

> "The model is 89% accurate."

Instead say:

> "The temporal evaluation produced approximately 0.892 ROC-AUC and 0.784 PR-AUC under the current validation design."

---

# 23. Temporal validation

There were 41 unique event dates.

The dates were split into approximately:

```text
32 training dates
9 validation dates
```

giving:

```text
268 training rows
80 validation rows
```

with:

```text
20 validation positives
60 validation negatives
```

This is preferable to a random row split because rows from the same event date are not scattered between train and validation.

---

# 24. Spatial validation

Spatial validation tested held-out 2° × 2° geographic regions.

The land-cover spatial experiment produced approximately:

```text
Mean ROC-AUC = 0.6076
Mean PR-AUC  = 0.4177
```

The final waterway-enhanced spatial experiment improved to:

```text
Mean ROC-AUC = 0.8674
Mean PR-AUC  = 0.7357
```

Spatial validation matters because a model can appear strong when validation locations are geographically close to training locations.

---

# 25. Why spatial performance must be discussed

Coordinates had strong predictive value.

Road proximity also had strong predictive value.

Therefore the model may learn spatial patterns and accessibility/reporting structure in addition to physical landslide susceptibility.

A strong project answer is:

> We therefore did not rely only on temporal validation. We also tested geographic holdouts and matched-background datasets to understand whether the model generalizes spatially and whether sampling structure affects the result.

---

# 26. Final feature importance

Reported final XGBoost importance:

| Feature | Importance |
|---|---:|
| distance_to_road_m | 0.148812 |
| landcover_class_40 | 0.147042 |
| longitude | 0.058127 |
| elevation_m | 0.055484 |
| landcover_class_30 | 0.050248 |
| slope_deg | 0.044074 |
| rainfall_daily | 0.040562 |
| latitude | 0.039644 |
| distance_to_waterway_m | 0.038654 |
| rainfall_max_3day | 0.038555 |
| rainfall_max_7day | 0.037918 |
| rainy_days_7day | 0.034942 |
| rainfall_3day | 0.033893 |
| aspect_deg | 0.027754 |
| rainfall_7day | 0.027334 |
| rainfall_30day | 0.026880 |
| rainfall_intensity | 0.025660 |
| rainfall_mean | 0.022983 |
| landcover_class_50 | 0.022730 |
| rainfall_max_30day | 0.022417 |
| rainfall_15day | 0.021031 |
| rainfall_max | 0.018760 |
| landcover_class_10 | 0.016496 |
| rainfall_event | 0 |
| landcover_class_60 | 0 |
| landcover_class_70 | 0 |
| landcover_class_80 | 0 |
| landcover_class_100 | 0 |

Feature importance is model contribution, not causal importance.

---

# 27. Why XGBoost?

XGBoost is a gradient-boosted decision-tree method.

It fits the current problem because:
- the current dataset is tabular;
- the sample size is relatively small;
- relationships can be nonlinear;
- feature interactions can matter;
- missing numeric values can be handled;
- engineered environmental features fit naturally into tree-based models.

The current configuration uses:

```text
n_estimators=300
max_depth=4
learning_rate=0.05
subsample=0.8
colsample_bytree=0.8
reg_lambda=1
tree_method=hist
random_state=42
scale_pos_weight=3
```

---

# 28. Prediction process

The prediction script is:

```text
scripts/predict_landslide_risk.py
```

It loads:

```text
NER_final_xgboost.json
```

and predicts from:

```text
prediction_input.csv
```

to:

```text
prediction_output.csv
```

Conceptually:

```text
new location
+
new environmental conditions
       |
       v
feature preparation
       |
       v
trained XGBoost
       |
       v
probability
       |
       v
risk category
```

---

# 29. Risk thresholds

Current prototype thresholds:

```text
probability < 0.30      → Low
0.30 to < 0.60          → Moderate
0.60 to < 0.80          → High
>= 0.80                 → Very High
```

These are **prototype presentation thresholds**.

They are not yet validated emergency-warning thresholds.

Before operational deployment, thresholds should be selected and calibrated according to:
- intended use;
- acceptable false-positive rate;
- acceptable false-negative rate;
- probability calibration;
- prospective testing.

---

# 30. Example prediction

A valid NER test point:

```text
longitude = 91.963029
latitude  = 25.518263
```

produced approximately:

```text
probability = 0.98422
risk = Very High
```

This confirms the prediction pipeline works technically.

It does **not** mean that a landslide is guaranteed to occur.

---

# 31. API

The FastAPI service is:

```text
api.py
```

Endpoints:

```text
GET /
POST /predict
```

The API accepts the model features and returns:

```text
longitude
latitude
probability
risk
```

Dependencies include:

```text
fastapi
uvicorn
xgboost
scikit-learn
```

---

# 32. API validation requirement

A previous test used:

```text
longitude = 76.135
latitude = 11.465
```

This is outside the Northeast model region.

It also used:

```text
landcover_class = 2
```

which is unsupported by the current trained feature representation.

That test should not be interpreted as model performance.

The API should reject:
1. locations outside the NER boundary;
2. land-cover classes not in:

```text
10, 30, 40, 50, 60, 70, 80, 100
```

Recommended messages:

```text
Location is outside the Northeast India study area.
```

and:

```text
Unsupported landcover_class. Expected one of: 10, 30, 40, 50, 60, 70, 80, 100.
```

---

# 33. Is the model predictive?

**Yes.**

Historical landslides provide the training labels.

At prediction time the model receives the environmental/geospatial conditions and estimates risk.

The future landslide label is unknown and is exactly what the model is intended to predict.

---

# 34. Is it real-time?

The inference step can be fast, but the current system is **not yet a complete real-time early-warning pipeline**.

The current prototype relies on:
- historical 2017 rainfall;
- static 2021 land cover;
- static DEM;
- static roads;
- static waterways.

A real-time system requires automated current/forecast data ingestion.

---

# 35. What is needed for real-time operation?

Future inputs could include:

```text
current rainfall
forecast rainfall
recent rainfall accumulation
soil moisture
satellite-derived conditions
```

Static inputs could include:

```text
DEM
slope
aspect
land cover
geology
road distance
waterway distance
```

Then:

```text
live/forecast data
+
static susceptibility factors
→ ML model
→ risk probability
```

---

# 36. Soil moisture status

Soil moisture was part of the broader project concept, but it is **not currently included in the final trained model**.

Correct answer:

> Soil moisture is a planned future predictor, not a current live model input.

---

# 37. Satellite imagery status

The model does not currently ingest raw satellite images.

It currently uses an extracted land-cover product.

Future work could derive:
- vegetation indices;
- surface-change indicators;
- disturbance indicators;
- moisture indicators;
- temporal satellite features.

---

# 38. Why not deep learning?

The current input is small-sample tabular data.

XGBoost is appropriate for the current representation.

Deep learning becomes more attractive when the project has much more data, especially:
- image patches;
- long time series;
- large multi-year datasets;
- satellite image sequences.

---

# 39. Why not CNN?

CNNs are designed for spatial/image data.

The current model does not directly ingest raw satellite image patches.

It uses engineered tabular predictors.

---

# 40. Why not LSTM?

LSTM/sequence models are designed for temporal sequences.

The current prototype compresses rainfall history into engineered windows such as 3-day, 7-day, 15-day, and 30-day features.

A future version could instead feed full time series into a sequence model.

---

# 41. Important limitations

Current limitations include:

1. only 2017 events are currently used for the prototype training;
2. only 348 samples are used;
3. background points are not guaranteed true negatives;
4. rainfall is spatially aggregated;
5. WorldCover is 2021 while events are 2017;
6. not every WorldCover class is represented in training samples;
7. coordinates carry substantial predictive signal;
8. road proximity may reflect reporting/accessibility bias;
9. risk thresholds are not operationally calibrated;
10. current inputs are not fully live/automated;
11. there is no prospective unseen-year operational test yet;
12. soil moisture is not currently integrated.

---

# 42. Most important future improvements

Priority improvements:

1. Multi-year landslide training.
2. Multi-year rainfall.
3. Spatially resolved rainfall.
4. Current and forecast rainfall.
5. Soil moisture.
6. Better background/control sampling.
7. More complete land-cover representation.
8. Geology/lithology if reliable data is available.
9. Geographic holdout validation.
10. Chronological holdout validation.
11. Probability calibration.
12. Operational threshold selection.
13. Prospective testing on unseen future periods.

---

# 43. Recommended strong validation design

A future design could use chronological splits such as:

```text
earlier years → training
later year    → validation
latest unseen year → final test
```

The exact years should be selected after verifying data completeness and quality.

For geographic generalization:

```text
training regions → training
held-out regions → test
```

The final test period/region must remain unseen during model development.

---

# 44. Important things NOT to claim

Do not say:

- "The model is 89% accurate."
- "The model predicts every landslide."
- "The model predicts the exact date of a landslide."
- "Very High means a landslide will definitely occur."
- "Roads cause landslides because road distance is important."
- "All land-cover classes are represented."
- "The model currently uses live rainfall."
- "The model currently uses live soil moisture."
- "The model was trained on all 2007–2017 landslides."
- "The probability is a calibrated real-world percentage."
- "The model works everywhere outside Northeast India."

---

# 45. Good claims to make

You can say:

> We built a working XGBoost landslide-risk prediction prototype for Northeast India.

> The prototype learns from historical landslide examples and environmental/geospatial predictors.

> The current training dataset contains 348 samples: 87 recorded landslide locations and 261 sampled background locations.

> The model uses terrain, rainfall-derived features, land cover, road proximity, waterway proximity, and geographic coordinates.

> We evaluated the model using temporal and spatial validation and also performed matched-background checks.

> The final prototype produced approximately 0.892 ROC-AUC and 0.784 PR-AUC in its temporal evaluation.

> These are prototype evaluation results, not a claim of operational accuracy.

---

# 46. Common viva/interview questions and answers

## What is the target variable?

`y`: 1 for a recorded landslide event and 0 for a sampled background location.

## How many samples?

348 total: 87 positive and 261 background.

## Why 3 negatives per positive?

To create a simple 3:1 background-to-positive prototype sampling design.

## Are the negatives confirmed non-landslides?

No. They are background locations with no recorded event in the source inventory.

## What is the algorithm?

XGBoost.

## Why XGBoost?

Small tabular dataset, nonlinear relationships, feature interactions, and good handling of structured predictors.

## What are the inputs?

Terrain, rainfall, land cover, road distance, waterway distance, latitude, longitude.

## What is the output?

A landslide-risk probability and a prototype risk category.

## Can it predict future landslides?

Yes, in the intended predictive sense. Historical events train it; future environmental conditions are evaluated without knowing the future label.

## Can it predict the exact date?

No. The current model estimates risk for supplied conditions, not exact event timing.

## Can it predict the exact location?

It can estimate risk for a supplied location. A future map-based system could run the model over many locations.

## Why only eight land-cover classes?

Because those were the classes represented at the selected 348 training points. It was a sampling outcome, not a declaration that other classes are unimportant.

## Why include coordinates?

They capture spatial variation, but can also act as proxies for unmodeled geography.

## Why spatial validation?

To test whether the model generalizes to geographic areas different from its training locations.

## Why are spatial results important?

A model can perform well on nearby locations without truly generalizing to new geographic regions.

## What is the biggest limitation?

The current prototype has limited training data and lacks fully spatially resolved real-time environmental inputs.

## What would you improve next?

Multi-year data, spatial rainfall, soil moisture, better sampling, geology, stronger geographic/temporal holdouts, calibration, and prospective testing.

---

# 47. Non-technical explanation

Use this if someone asks you to explain it simply:

> "We give the model examples of places where landslides were recorded and background locations where no landslide was recorded in our dataset. For each location, we provide information such as rainfall, slope, elevation, land cover, distance to roads and waterways, and geographic position. XGBoost learns patterns associated with the historical landslide examples. When we give it new environmental conditions, it estimates the probability that those conditions are associated with landslide risk."

---

# 48. One-sentence explanation

> **It is an XGBoost-based ML engine that learns from historical landslide and environmental data and estimates landslide risk for new geographic and environmental conditions.**

---

# 49. Project file structure

```text
landslde_project/
├── api.py
├── data/
│   ├── boundaries/
│   ├── dem/
│   ├── landcover/
│   ├── landslides/
│   ├── rainfall/
│   └── roads/
└── scripts/
    ├── clip_dem_to_ner.py
    ├── create_dem_mosaic.py
    ├── create_terrain_features.py
    ├── create_training_samples.py
    ├── extract_terrain_predictors.py
    ├── assign_training_dates.py
    ├── create_training_features.py
    ├── train_baseline_xgboost.py
    ├── evaluate_without_coordinates.py
    ├── extract_landcover_predictor.py
    ├── evaluate_landcover_xgboost.py
    ├── evaluate_spatial_xgboost.py
    ├── extract_road_predictor.py
    ├── create_landcover_road_features.py
    ├── evaluate_landcover_road_xgboost.py
    ├── evaluate_spatial_road_xgboost.py
    ├── create_road_matched_dataset.py
    ├── evaluate_matched_xgboost.py
    ├── extract_waterway_predictor.py
    ├── evaluate_landcover_road_waterway_xgboost.py
    ├── evaluate_spatial_road_waterway_xgboost.py
    ├── evaluate_matched_waterway_xgboost.py
    ├── train_final_xgboost.py
    └── predict_landslide_risk.py
```

---

# 50. Key output files

```text
data/boundaries/NER_boundary.gpkg

data/landslides/processed/NER_landslides_boundary_filtered.csv
data/landslides/processed/NER_landslides_2017_positive.csv
data/landslides/processed/NER_training_samples.csv
data/landslides/processed/NER_training_features.csv
data/landslides/processed/NER_training_features_landcover.csv
data/landslides/processed/NER_training_features_landcover_road.csv
data/landslides/processed/NER_training_features_landcover_road_waterway.csv
data/landslides/processed/NER_final_xgboost.json

data/dem/NER_DEM.tif
data/dem/NER_slope.tif
data/dem/NER_aspect.tif

data/landcover/processed/NER_WorldCover_2021.tif

data/rainfall/processed/NER_daily_rainfall.csv
data/rainfall/processed/NER_rainfall_features.csv

scripts/train_final_xgboost.py
scripts/predict_landslide_risk.py
api.py
```

---

# 51. Final project status

The correct maturity description is:

> **Working ML prototype / proof of concept with an end-to-end training and prediction pipeline.**

It is not yet a fully validated operational early-warning system.

The strongest current evidence is that the model can learn useful signal from the prototype data and can generate predictions, while the validation experiments also expose important generalization and sampling limitations.

---

# 52. Final presentation script

### Problem

> Northeast India has complex terrain and environmental conditions that can contribute to landslide risk. We are developing an ML-based system to estimate that risk.

### Data

> We use historical landslide records and environmental/geospatial predictors including terrain, rainfall, land cover, road proximity, waterway proximity, and geographic coordinates.

### ML

> We train an XGBoost model using 87 recorded 2017 landslide locations and 261 sampled background locations.

### Evaluation

> We use temporal validation, spatial validation, and matched-background checks instead of relying only on a random train-test split.

### Result

> The current final prototype achieved approximately 0.892 ROC-AUC and 0.784 PR-AUC in temporal evaluation, with additional spatial and matched-background evaluation.

### Limitation

> The prototype is still limited by the small training sample, spatially aggregated rainfall, 2021 land cover for 2017 events, incomplete representation of land-cover classes, and lack of multi-year prospective testing.

### Future

> We plan to add multi-year data, spatial current/forecast rainfall, soil moisture, stronger sampling and validation, calibration, and prospective testing.

---

# 53. Final checklist for an operational version

- [ ] Multi-year landslide inventory
- [ ] Multi-year rainfall
- [ ] Spatial rainfall
- [ ] Current/forecast rainfall
- [ ] Soil moisture
- [ ] Better background sampling
- [ ] Adequate land-cover representation
- [ ] Geology/lithology where available
- [ ] Spatial holdout testing
- [ ] Temporal holdout testing
- [ ] Independent final test period
- [ ] Probability calibration
- [ ] Validated risk thresholds
- [ ] API boundary/input validation
- [ ] Automated data-quality monitoring
- [ ] Prospective real-world testing

Until these are completed, the scientifically accurate label is:

> **Northeast India Landslide ML Prediction Prototype**
