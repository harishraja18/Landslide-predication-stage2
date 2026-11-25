# Future Risk Model Summary

## Objective
Build a realistic landslide risk prototype for the North Eastern Region (NER) using the project's current data and a time-aware validation setup.

## Scope
This is a prototype, not a production operational forecasting system.

The model is restricted to the NER area and uses available terrain, rainfall, road, waterway, and land-cover information.

## Model type
XGBoost classifier

## Validation strategy
Chronological temporal split, not random splitting.

- Train dates: earliest period
- Validation dates: middle period
- Test dates: latest period

This is a stronger and more defensible setup for risk forecasting than random train/test splitting.

## Verified results
The temporal POC script was run successfully using the current dataset.

Observed test metrics:
- ROC-AUC: 0.9133
- PR-AUC: 0.7970
- Precision @ 0.5: 0.7778
- Recall @ 0.5: 0.7000

These metrics are promising for a prototype and show that the model can rank risk-relevant locations under a time-aware validation setup.

## Important limitation
The current data still comes from a historical susceptibility-style setup, not a full future-event dataset with a validated 24h/48h/7d target. Therefore, the model should be described as a future-risk prototype rather than a real-time forecast engine.

## Interpretation
This model is suitable for:
- NER-scoped prototype risk estimation
- ranking higher-risk locations relative to historical conditions
- research comparison and iterative improvement

It is not yet suitable for:
- official operational warnings
- real-time disaster alerts without additional temporal data
- claims of scientifically calibrated future landslide forecasting

## Recommended final framing
Use wording such as:

"A Northeast India landslide risk prototype using environmental and terrain predictors under a temporal validation framework."

Avoid wording such as:

"a real-time landslide forecasting system"

unless additional time-aware event data, soil moisture, and future-horizon labels are added.

## Model artifacts
- Model: data/landslides/processed/NER_future_risk_poc.json
- Predictions: data/landslides/processed/NER_future_risk_poc_predictions.csv

## Next step
The next improvement should focus on adding a true future-horizon target (for example 24h/48h/7d), plus more temporal dynamic variables such as soil moisture where available.
