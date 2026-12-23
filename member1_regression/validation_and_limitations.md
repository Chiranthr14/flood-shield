# FloodShield — Member 1 Validation & Limitations Note

**Component:** Member 1 – Flood Water-Level Prediction (Regression)  
**Target Variable:** `Peak Flood Level (m)` (absolute water level above Mean Sea Level)  
**Dataset:** INDOFLOODS (`floodevents_indofloods.csv`, `precipitation_variables_indofloods.csv`, `catchment_characteristics_indofloods.csv`, `metadata_indofloods.csv`)

> **Advisory:** FloodShield is an academic flood-risk decision-support prototype. It is **not an official flood warning system** and must not be used for emergency evacuation or operational life-safety decisions.

---

## 1. Data Alignment & Leakage Prevention

- **Merging keys:**
  - `floodevents_indofloods.csv` `(4548, 13)` and `precipitation_variables_indofloods.csv` `(4548, 11)` join 1-to-1 on **`EventID`** (`4,548 / 4,548` exact match).
  - **`GaugeID`** is derived from `EventID` (dropping the trailing `-<event_num>`), matching all **`155 / 155`** gauges in both `catchment_characteristics_indofloods.csv` and `metadata_indofloods.csv`.
- **Excluded post-event / leakage columns:** `Peak Discharge Q (cumec)`, `Flood Volume (cumec)`, `Num Peak FL`, `Peak FL Date`, `Peak Discharge Date`, `End Date`, `Event Duration (days)`, `Time to Peak (days)`, `Recession Time (day)`, and `Flood Type`.
- **Selected pre-event inputs (28 numeric features, zero missing values):**
  - Antecedent cumulative rainfall (`T1d`–`T10d`)
  - Seasonality (`Month` derived from `Start Date`)
  - Fixed gauge metadata (`Warning Level`, `Danger Level`, `Latitude`, `Longitude`, `Catchment Area`)
  - Static physical catchment characteristics (`Stream Order`, `Drainage Area`, `Catchment Relief`, `Form Factor`, `Relief Ratio`, `Elongation Ratio`, `Circularity Ratio`, `Drainage Density`, `Annual Precipitation`, `Precipitation Seasonality`, `Urban percentage`, `Population Density`)

---

## 2. Data Cleaning Decisions

1. **Missing `Danger Level`:** 97 events (from two Gopalkheda gauges in Maharashtra) lacked `Danger Level`. These were imputed using `Warning Level + 1.08 m` (the dataset's median gap between `Danger Level` and `Warning Level`).
2. **Extreme datum/recording anomalies:** 149 events (`3.28%`) had `Peak Flood Level - Warning Level` outside `[-5 m, 20 m]` (for example, Kukkalthurai `INDOFLOODS-gauge-833-3` recorded `4485.00 m` against a `1496.40 m` warning level, and Hoshangabad `INDOFLOODS-gauge-472-57` recorded `1172.36 m` against `292.80 m`). Removing these left **4,399 clean flood events** across 155 gauges.

---

## 3. Validation Strategy (Chronological vs Random)

To reflect real-world forecasting — predicting **future** floods from **past** records — the primary validation uses a **chronological 80/20 split** sorted by `Start Date`:

| Split | Rows | Date Range | Unique Gauges | Unseen Gauges in Test |
| :--- | ---: | :--- | ---: | ---: |
| **Train (earliest 80%)** | 3,519 | `1965-07-21` to `2013-06-26` | 101 | — |
| **Test (latest 20%)** | 880 | `2013-06-27` to `2020-09-24` | 132 | **49** |

A random 80/20 split was also computed strictly as a reference comparison to quantify how much random splitting overestimates tree-model generalization.

---

## 4. Regression Metrics Summary

### A) Direct Target: `Peak Flood Level (m)` — Chronological Split (Primary)
| Model | MAE (m) | RMSE (m) | R² Score |
| :--- | ---: | ---: | ---: |
| **Linear Regression (Saved as `regression_model.joblib`)** | **1.5371** | **2.7083** | **0.999859** |
| Random Forest Regressor | 7.4675 | 49.3609 | 0.953200 |
| Decision Tree Regressor | 8.3088 | 46.9725 | 0.957619 |

### B) Direct Target: `Peak Flood Level (m)` — Random Split (Reference Only)
| Model | MAE (m) | RMSE (m) | R² Score |
| :--- | ---: | ---: | ---: |
| Linear Regression | 1.1543 | 1.9021 | 0.999918 |
| Random Forest Regressor | 1.1785 | 2.3200 | 0.999878 |
| Decision Tree Regressor | 1.3743 | 2.5650 | 0.999851 |

**Key validation finding:** On a random split, tree models memorize every gauge's elevation across years and appear nearly equal to Linear Regression. On the realistic **chronological split**, **49 future gauges are unseen during training**, causing direct Decision Tree and Random Forest RMSE to jump above **46–49 m**. **Linear Regression** generalizes cleanly (`RMSE: 2.71 m`) because it linearly follows `Warning Level` / `Danger Level`.

### C) Residual Target: `Rise Above Warning Level` (`Peak - Warning Level`) — Chronological Split
| Model | Rise R² | Reconstructed Peak MAE (m) | Reconstructed Peak RMSE (m) |
| :--- | ---: | ---: | ---: |
| **Linear Regression** | -0.0504 | **1.5371** | **2.7083** |
| Random Forest Regressor (`rise_rf_model.joblib`) | -0.2326 | 1.6349 | 2.9337 |
| Decision Tree Regressor | -0.5806 | 1.7233 | 3.3222 |

Predicting the rise above `Warning Level` reduces Random Forest's chronological RMSE by **~94%** (`49.36 m` → `2.93 m`).

---

## 5. Known Limitations

1. **Raw R² is dominated by baseline elevation:** Because `Warning Level` spans ~2 m to ~1,500 m MSL across Indian river basins, raw `Peak Flood Level (m)` achieves `R² > 0.999` even when the harder `Rise Above Warning Level` prediction has negative `R²` on unseen future gauges. Emergency planners should inspect **MAE/RMSE in meters** rather than raw `R²` alone.
2. **Missing operational & real-time inputs:** INDOFLOODS provides antecedent rainfall (`T1d`–`T10d`) and static catchment traits, but does **not** include upstream real-time river discharge, reservoir/dam releases, soil moisture sensors, or short-range weather radar forecasts.
3. **Historical gauge & datum errors:** At least 149 records showed extreme discrepancies relative to station `Warning Level` (possible unit/decimal/datum shifts). Threshold-based filtering removes obvious outliers, but subtler datum shifts may remain.
4. **Geographic & temporal scope:** Trained on 155 INDOFLOODS gauges (events through September 2020). Extrapolation to unmonitored regions, flash-flood urban drains, or changing climate extremes requires local recalibration.
5. **No uncertainty intervals:** Current point predictions (`regression_model.joblib`) do not provide prediction intervals or probabilistic flood confidence bounds.
6. **Dataset provenance note:** Verify license and citation requirements of the INDOFLOODS dataset before any public redistribution (the project brief lists NOAA Climate Data Online and Kaggle as suggested open-source options).
