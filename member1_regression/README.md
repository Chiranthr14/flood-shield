# Member 1 – Flood Water-Level Prediction (Regression)

Predicts **Peak Flood Level (m)** (above Mean Sea Level) using historical INDOFLOODS flood events, antecedent cumulative rainfall (`T1d`–`T10d`), seasonality (`Month`), fixed gauge metadata, and physical catchment characteristics.

> **Advisory:** This model is an academic decision-support prototype and is **not an official flood warning system**.

## Files in This Folder
- `regression.ipynb` — Fully executed notebook (EDA, cleaning, leakage prevention, chronological 80/20 validation vs. random split, model comparison, bonus residual-target insight)
- `build_notebook.py` — Script to regenerate `regression.ipynb` from scratch
- `validation_and_limitations.md` — Standalone validation & limitations note for the team submission
- `models/regression_model.joblib` — Best chronologically validated direct model (**Linear Regression**, 28 features)
- `models/model_metadata.json` — Exact ordered feature list, metrics, chronological date ranges, and sample input JSON
- `results/*.png` — EDA, correlation heatmap, chronological vs. random comparison, diagnostics, and feature-importance plots

## Chronological Validation Summary (Primary Evaluation)
- **Train (earliest 80%):** `1965-07-21` to `2013-06-26` (3,519 events, 101 gauges)
- **Test (latest 20%):** `2013-06-27` to `2020-09-24` (880 events, 132 gauges including **49 unseen gauges**)
- **Best Direct Model (`Linear Regression`):** `MAE = 1.5371 m` | `RMSE = 2.7083 m` | `R² = 0.999859`

## Quick Integration Snippet for Member 4 (Dashboard)

```python
import json
import joblib
import pandas as pd

with open("member1_regression/models/model_metadata.json") as f:
    meta = json.load(f)

features = meta["features"]  # 28 required numeric features in exact order
model = joblib.load("member1_regression/models/regression_model.joblib")

# Build input DataFrame using the sample input (or live user/dashboard inputs)
X_input = pd.DataFrame([meta["sample_input"]])[features]
predicted_peak_level_m = float(model.predict(X_input)[0])
print(f"Predicted Peak Flood Level: {predicted_peak_level_m:.2f} m")
```

Note: The bonus `rise_rf_model.joblib` (86 MB) is excluded from git to keep the repository lightweight. Re-running `regression.ipynb` with the four INDOFLOODS CSVs regenerates it locally if needed.
