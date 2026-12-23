# Member 2 Integration Handoff — Flood Severity Classification

**Prepared for:** Member 4 (Integration / Backend)  
**Branch:** `member2-classification` (base commit `7a99561`; new artifacts below are currently **untracked and uncommitted**)  
**Status:** Final single-pass test evaluation completed (`final_test_v1`). **No retraining, tuning, or post-test model selection performed.**

---

## 1. Frozen Primary Model Artifact

| Field | Exact Value |
| --- | --- |
| **Model role** | `PRIMARY` (frozen before Test evaluation) |
| **Model family** | `ExtraTreesClassifier` inside `sklearn.pipeline.Pipeline` |
| **Feature set** | `A1_geomorph_inc` (`17` raw input features → `27` encoded features) |
| **Saved file path** | `member2_classification/models/step2_5_v1/A1_geomorph_inc_extra_trees.joblib` |
| **File size** | `3,812,492` bytes (~`3.64 MiB`) |
| **SHA-256** | `8c7c8c2ada86f3092c26a53173f0b2957a141febbba09a60bfd5b320dadabdfa` |
| **Decision threshold** | **`0.50`** (fixed; do **not** tune on Test) |
| **Pipeline steps** | `['preprocessing', 'classifier']` (`ColumnTransformer` → `ExtraTreesClassifier`) |
| **Classifier hyperparameters** | `n_estimators=400`, `max_depth=6`, `min_samples_leaf=5`, `max_features=0.5`, `class_weight='balanced_subsample'`, `criterion='gini'`, `bootstrap=False`, `random_state=42`, `n_jobs=-1` |
| **Target classes (`clf.classes_`)** | `[0, 1]` → **`0 = "Flood"`**, **`1 = "Severe Flood"`** |
| **Training split** | `1965–2008` (`3,158` events; `2,102` Flood / `1,056` Severe Flood [`33.44%`]) |

> **Do NOT confuse with the legacy baseline:** `member2_classification/models/flood_classifier.pkl` (from `member2_classification/train.py`) uses `29` features including `Warning Level`, `Danger Level`, `Latitude`, `Longitude`, and `2010`/`2015` anthropogenic snapshots. It is preserved unmodified for history only and **must not** be used as the Member 2 production/integration model.

### Other Frozen Reference Artifacts (Secondary / Baselines — Not Primary)

| Role | Path | Feature Set (`n`) | Threshold |
| --- | --- | --- | --- |
| Secondary model | `member2_classification/models/step2_5_v1/A1_geomorph_cum_random_forest.joblib` | `A1_geomorph_cum` (`17`, uses `T1d–T10d`) | `0.50` |
| Secondary baseline | `member2_classification/models/final_test_v1/A0_inc_logistic_regression_frozen.joblib` | `A0_inc` (`11`, dynamic-only) | `0.50` |
| Secondary baseline | `member2_classification/models/step2_5_v1/A1_inc_logistic_regression.joblib` | `A1_inc` (`19`, adds climatology normals) | `0.50` |

Diagnostic-only models (`A2_inc`, `A3`, `A4`) are archived under `models/step2_v1/` and `models/step2_5_v1/` and **must not** replace the primary model.

---

## 2. Exact Required Input Features & Feature Order (`17` Features)

Verified directly from `pipe.named_steps["preprocessing"].feature_names_in_`:

| # | Exact Column Name | Type | Unit / Definition | Preprocessing (fitted on `1965–2008` Train) | Train Median / Mode |
| --- | --- | --- | --- | --- | --- |
| 1 | `d1` | numeric (`float`) | Catchment rainfall **1 day before** flood `Start Date` (`T1d`) | `SimpleImputer(strategy="median")` | `25.40214` |
| 2 | `d2` | numeric (`float`) | Daily rainfall **2 days before** `Start Date` (`T2d - T1d`) | `SimpleImputer(strategy="median")` | `19.985267` |
| 3 | `d3` | numeric (`float`) | Daily rainfall **3 days before** `Start Date` (`T3d - T2d`) | `SimpleImputer(strategy="median")` | `13.282827` |
| 4 | `d4` | numeric (`float`) | Daily rainfall **4 days before** `Start Date` (`T4d - T3d`) | `SimpleImputer(strategy="median")` | `10.518385` |
| 5 | `d5` | numeric (`float`) | Daily rainfall **5 days before** `Start Date` (`T5d - T4d`) | `SimpleImputer(strategy="median")` | `10.009881` |
| 6 | `d6` | numeric (`float`) | Daily rainfall **6 days before** `Start Date` (`T6d - T5d`) | `SimpleImputer(strategy="median")` | `9.678487` |
| 7 | `d7` | numeric (`float`) | Daily rainfall **7 days before** `Start Date` (`T7d - T6d`) | `SimpleImputer(strategy="median")` | `9.187668` |
| 8 | `d8` | numeric (`float`) | Daily rainfall **8 days before** `Start Date` (`T8d - T7d`) | `SimpleImputer(strategy="median")` | `8.859146` |
| 9 | `d9` | numeric (`float`) | Daily rainfall **9 days before** `Start Date` (`T9d - T8d`) | `SimpleImputer(strategy="median")` | `8.608621` |
| 10 | `d10` | numeric (`float`) | Daily rainfall **10 days before** `Start Date` (`T10d - T9d`) | `SimpleImputer(strategy="median")` | `8.391023` |
| 11 | `Start Month` | numeric (`int`) | Calendar month of event onset (`1`–`12`) | `SimpleImputer(strategy="median")` | `8.0` |
| 12 | `Stream Order` | numeric (`int`) | Upstream catchment stream order (observed `1`–`7`) | `SimpleImputer(strategy="median")` | `4.0` |
| 13 | `Drainage Area` | numeric (`float`) | Upstream catchment drainage area (km², observed `24.7`–`305,683.8`) | `SimpleImputer(strategy="median")` | `8276.728516` |
| 14 | `Catchment Relief` | numeric (`int`) | Catchment elevation relief (m, observed `4`–`7,735`) | `SimpleImputer(strategy="median")` | `1014.0` |
| 15 | `Drainage Density` | numeric (`float`) | Catchment drainage density (dataset units, observed `7.33e-5`–`1.92e-4`) | `SimpleImputer(strategy="median")` | `0.00016` |
| 16 | `Soil type` | categorical (`str`) | Dominant catchment soil class *(case-sensitive)* | `SimpleImputer("most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | `"Vertisols"` |
| 17 | `lithology type` | categorical (`str`) | Dominant lithology class *(case-sensitive; note lowercase `l`)* | `SimpleImputer("most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | `"Metamorphics"` |

**Known One-Hot Categories (fitted on `1965–2008` Train):**
- `Soil type`: `['Acrisols', 'Cambisols', 'Leptosols', 'Lixisols', 'Luvisols', 'No dominant class', 'Vertisols']`  
  *(Note: `'Fluvisols'` exists in post-2008 gauges and is handled cleanly as all-zeros via `handle_unknown="ignore"`.)*
- `lithology type`: `['Acid plutonic rocks', 'Basic volcanic rocks', 'Metamorphics', 'No dominant class', 'Unconsolidated sediments']`  
  *(Note: `'Siliciclastic sedimentary rocks'` exists in post-2008 gauges and is handled cleanly as all-zeros via `handle_unknown="ignore"`.)*

**Explicitly NOT required / excluded from the primary model:**
- `Warning Level`, `Danger Level`, and any derived threshold differences/ratios
- `Latitude`, `Longitude`, `Basin`, `Basin_normalized`, `State`, `GaugeID`, `EventID`, `Station`
- `Population Density` (2010), `Urban percentage` (2015), `Land cover` (2015), `Road Density`
- `Annual Precipitation`, `KoppenGeiger Climate Type`
- Post-onset fields (`Peak Flood Level (m)`, `End Date`, `Peak FL Date`, `Peak Discharge Q (cumec)`, `Flood Volume (cumec)`, `Event Duration (days)`, `Time to Peak (days)`, `Recession Time (day)`)

---

## 3. Preprocessing & Inference Procedure

All imputation and one-hot encoding are **bundled inside the serialized `Pipeline`**. No external scaler is used (tree model — numeric features are not standardized).

**Only one external feature transformation is required if starting from raw cumulative INDOFLOODS rainfall (`T1d–T10d`):**
```python
d1 = T1d
d2 = max(T2d - T1d, 0.0)
...
d10 = max(T10d - T9d, 0.0)
```
*(In the clean pre-2020 dataset, `max(T_k - T_{k-1}, 0.0)` never clips real values; there were `0` monotonicity violations across all `4,548` events. `d1..d10` are strictly pre-onset per `variables_description_indofloods.pdf`.)*

### Loading & Predicting (Single Event or Batch)

```python
import joblib
import pandas as pd

MODEL_PATH = "member2_classification/models/step2_5_v1/A1_geomorph_inc_extra_trees.joblib"
THRESHOLD = 0.50

FEATURE_ORDER = [
    "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10",
    "Start Month",
    "Stream Order", "Drainage Area", "Catchment Relief", "Drainage Density",
    "Soil type", "lithology type",
]

LABEL_MAP = {0: "Flood", 1: "Severe Flood"}

def cum_to_inc_rainfall(t_values: dict) -> dict:
    """Convert cumulative T1d..T10d dict into non-overlapping d1..d10 dict."""
    out = {"d1": float(t_values["T1d"])}
    for i in range(2, 11):
        diff = float(t_values[f"T{i}d"]) - float(t_values[f"T{i-1}d"])
        out[f"d{i}"] = max(diff, 0.0)
    return out

pipe = joblib.load(MODEL_PATH)

def predict_events(events: list[dict]) -> list[dict]:
    df = pd.DataFrame(events)[FEATURE_ORDER]
    probs = pipe.predict_proba(df)  # shape (n, 2): col 0=Flood, col 1=Severe Flood
    results = []
    for p in probs:
        prob_severe = float(p[1])
        pred_class = int(prob_severe >= THRESHOLD)
        results.append({
            "predicted_class": pred_class,
            "predicted_label": LABEL_MAP[pred_class],
            "prob_flood": float(p[0]),
            "prob_severe_flood": prob_severe,
            "threshold_used": THRESHOLD,
        })
    return results
```

### Single-Event vs Complete-Dataframe Support (Smoke-Tested)

Verified directly against `A1_geomorph_inc_extra_trees.joblib`:
- **Single event:** **YES** — accepts a 1-row `pandas.DataFrame` (e.g., `pd.DataFrame([row])`). Does **not** require a full dataset or batch context.
- **Synthetic smoke-test output (not from Test set):**
  - Complete row → `predict = [1]`, `predict_proba = [[0.42669496, 0.57330504]]`
  - Row with missing numeric (`d10=NaN`) + unseen category (`Soil type="UnknownSoil"`) → handled gracefully without error (`predict = [0]`, `predict_proba = [[0.50013227, 0.49986773]]`)
  - Reordered columns → identical probabilities (`max |diff| = 1.11e-16`), because `ColumnTransformer` selects by column name. Passing columns in `FEATURE_ORDER` is still recommended.
- **Exact output of raw `pipe.predict_proba(X)`:** `numpy.ndarray` of shape `(n_samples, 2)` with columns `[P(Flood), P(Severe Flood)]`.
- **Exact output of raw `pipe.predict(X)`:** `numpy.ndarray` of integer labels `{0, 1}` (equivalent to `P(Severe Flood) >= 0.50`).

---

## 4. Environment, Dependencies & Missing Requirements

### Verified Runtime Versions (from `final_eval_metadata.json`)

| Dependency | Version Used |
| --- | --- |
| Python | `3.15.1` |
| `scikit-learn` | `1.10.0` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.2` |
| `joblib` | `1.6.0` |

> **Compatibility warning:** `joblib`-serialized `scikit-learn` pipelines are **not guaranteed** to deserialize safely across different minor versions of `scikit-learn` or `numpy`. Pin matching versions in Member 4's runtime environment (or validate deserialization + parity tests if running on a different version).

### Handoff Readiness & Remaining Requirements

1. **`requirements.txt` created:** `member2_classification/requirements.txt` pins `scikit-learn==1.10.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, and `joblib==1.6.0` (Python `3.15.1`). These packages still need to be installed into `backend/.venv` by Member 4.
2. **Standalone inference wrapper created:** `member2_classification/src/predict.py` provides `load_model()`, `load_catchment_lookup()`, `cum_to_inc_rainfall()`, `predict_single()`, and `predict_batch()` using the exact `17` features, fixed `threshold = 0.50`, SHA-256 verification, and explicit `scores_calibrated: false` flags.
3. **Catchment lookup file kept LOCAL ONLY (private transfer required):** A derived `155`-row `Open`-gauge lookup table (`member2_classification/data/catchment_lookup.csv`, `12,656` bytes, `0` nulls, `0` `Restricted` gauges) has been created locally and verified, **but is intentionally excluded from GitHub** (`.gitignore` line 10 keeps all `member2_classification/data/*.csv` ignored). **Member 4 must receive `catchment_lookup.csv` via an approved private transfer** (or accept all `6` static catchment features directly in API requests) until dataset licensing is conclusively verified.
4. **No probability calibration wrapper** is fitted on top of `ExtraTreesClassifier` (`Brier = 0.2185` on Test); treat `severe_flood_score` as an uncalibrated model score, not a strict empirical probability.
5. **Artifacts are currently untracked in Git** on branch `member2-classification` until staged, committed, and pushed.

---

## 5. Locked Final Test Results (`2014–2019`, `n = 741`, Single-Pass, `t = 0.50`)

Source: `member2_classification/results/final_test_v1/final_test_vs_val_comparison.csv`  
Test checksum: `5935234993590719004` (`416` Flood / `325` Severe Flood [`43.86%`]).

### Primary & Reference Models

| Role | Model (`Feature Set`) | Val F1 (`09–13`) | **Test F1 (`14–19`)** | Test Prec / Rec | Test Acc | Macro F1 | Test PR-AUC | Test ROC-AUC | Test Brier | Grouped CV `OOF` F1 / ROC-AUC *(`<=2013`)* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **PRIMARY** | **Extra Trees (`A1_geomorph_inc`)** | `0.5473` | **`0.6137`** | `0.6349` / `0.5938` | `0.6721` | `0.6644` | `0.6339` | `0.6950` | `0.2185` | `0.4491` / `0.5106` |
| Secondary | Random Forest (`A1_geomorph_cum`) | `0.4882` | `0.5185` | `0.6512` / `0.4308` | `0.6491` | `0.6213` | `0.6561` | `0.7083` | `0.2133` | `0.5125` / `0.5891` |
| Baseline | Logistic Regression (`A0_inc`) | `0.4426` | `0.4939` | `0.4894` / `0.4985` | `0.5520` | `0.5460` | `0.5148` | `0.5789` | `0.2485` | `0.4540` / `0.5788` |
| Baseline | Logistic Regression (`A1_inc`) | `0.4977` | `0.5196` | `0.5540` / `0.4892` | `0.6032` | `0.5908` | `0.5438` | `0.6319` | `0.2492` | `0.3482` / `0.4651` |

**Primary Test Confusion Matrix (`t = 0.50`):** `TN = 305`, `FP = 111`, `FN = 132`, `TP = 193`  
- `Flood` (`n=416`): Precision `0.6979`, Recall `0.7332`, F1 `0.7151`
- `Severe Flood` (`n=325`): Precision `0.6349`, Recall `0.5938`, F1 `0.6137`

### Key Primary Subgroup Performance on Test

Source: `member2_classification/results/final_test_v1/test_subgroup_breakdown.csv`

- **Seen vs unseen physical stations (`CanonStation5`):**
  - `seen_canon5_in_train` (`412` rows, `162` Sev): F1 `0.5606`, Acc `0.6917`, PR-AUC `0.6465`, ROC-AUC `0.7292`
  - `unseen_canon5_new_in_test` (`233` rows, `141` Sev): F1 `0.7500`, Acc `0.7082`, PR-AUC `0.7014`, ROC-AUC `0.6647`
- **Threshold-edge subgroups:**
  - `wl_eq_dl` (`64` rows, `100%` Severe by definition): `62/64` predicted Severe (`Recall = 0.9688`)
  - `wl_lt_dl` (`677` rows, `261` Sev): F1 `0.5209`, Acc `0.6440`, PR-AUC `0.5642`, ROC-AUC `0.6546`
  - `missing_danger_level` (`7` rows, `0` Sev): `0/7` predicted Severe (`Acc = 1.000`)
- **Reliability subgroups:**
  - `safe_reliability` (`647` rows, `280` Sev): F1 `0.6199`, Acc `0.6986`, PR-AUC `0.6507`, ROC-AUC `0.7183`
  - `caution_reliability` (`94` rows, `45` Sev): F1 `0.5862`, Acc `0.4894`, PR-AUC `0.5592`, ROC-AUC `0.5714`

---

## 6. Critical Limitations to Surface in Integration / UI

1. **Moderate predictive power — decision-support only:** On non-degenerate stations (`WL < DL`, `n = 677`), Primary `Extra Trees` achieves `F1 = 0.5209` and `ROC-AUC = 0.6546`. Never present predictions as guaranteed warnings or substitutes for official CWC alerts/thresholds.
2. **Unseen-station generalization gap:** `CanonStation5` `GroupKFold` (`<= 2013`) is substantially harder (`OOF F1 = 0.4491`, `ROC-AUC = 0.5106`) than chronological evaluation. Chronological metrics measure future-year performance (mostly seen gauges); grouped CV measures completely unseen stations. They must **not** be conflated.
3. **Rainfall data cutoff in 2020:** All `55` raw INDOFLOODS events in `2020` have `T1d = 0.0` (`54/55` have `T1d–T10d = 0.0`) and were excluded from the benchmark. If live/uploaded data feeds all-zero rainfall unexpectedly, warn the user rather than returning silent normal-looking scores.
4. **Missing/unverified metadata in raw source data:**
   - `97` raw events (`gauge-562`, `gauge-636`) lack `Danger Level`.
   - `69` raw events (`64` in Test `2018–2019`) have `Warning Level == Danger Level` (trivially `100%` Severe by definition).
   - `5` exact-geometry duplicate physical-station pairs exist in raw INDOFLOODS (including unresolved conflicting labels at `Nanipalsan` [`208`/`294`] and `Katwa` [`1056`/`1100`]); raw records were retained and flagged rather than silently deleted.
5. **Pre-onset rainfall definition:** `d1–d10` are derived strictly from antecedent pre-onset `T1d–T10d` (per `variables_description_indofloods.pdf`). Ensure upstream integration computes rainfall **strictly before** flood `Start Date` to avoid lookahead leakage.
6. **Development history disclosure:** `288` cumulative Validation evaluations preceded the single final Test pass (`final_test_v1`). Test was never used for tuning or post-hoc re-selection.

---

## 7. Key Reference Files in `member2_classification/`

- Data preparation & flags: `member2_classification/src/prepare_data.py`
- Standalone inference wrapper: `member2_classification/src/predict.py`
- Runtime dependencies: `member2_classification/requirements.txt`
- Local-only lookup (NOT in GitHub; private transfer): `member2_classification/data/catchment_lookup.csv`
- Canonical station & split manifests: `member2_classification/results/data_prep/{split_manifest.csv, canonical_station_map.csv, basin_normalization_map.json, data_prep_summary.json}`
- Step 2.5 training script & audit: `member2_classification/src/step2_5_temporal_and_rainfall.py`, `member2_classification/results/step2_5_v1/`
- Final single-pass evaluation script & outputs: `member2_classification/src/step3_final_test_eval.py`, `member2_classification/results/final_test_v1/`
- Step 4 error analysis: `member2_classification/ERROR_ANALYSIS_REPORT.md`, `member2_classification/results/error_analysis_v1/`
- Step 5 controlled experiments: `member2_classification/results/step5_v1/STEP5_REPORT.md`
- Packaging & integration audits: `member2_classification/MEMBER2_INTEGRATION_AUDIT.md`, `member2_classification/GITHUB_PACKAGING_AUDIT.md`
- Legacy baseline (do not deploy): `member2_classification/train.py`, `member2_classification/models/flood_classifier.pkl`, `member2_classification/results/model_info.json`

---

## 8. Dataset Provenance & Licensing

- **Source dataset:** INDOFLOODS (*Indian Observational Flood Events Database*), consumed locally from `member2_classification/data/` (`floodevents_indofloods.csv`, `precipitation_variables_indofloods.csv`, `catchment_characteristics_indofloods.csv`, `metadata_indofloods.csv`).
- **Local licence verification status:** **NOT conclusively verified.** No `LICENSE`, `NOTICE`, attribution file, or dataset README exists inside this repository (`README.md` is empty). The exact source archive/version from which the local CSVs were downloaded is not recorded locally.
- **Known external reference (unverified against local archive):** Public search indicates INDOFLOODS on Zenodo (`10.5281/zenodo.14584654`, *Kuntla & Saharia, 2025*; *BAMS* `10.1175/BAMS-D-24-0008.1`) carries a **CC BY 4.0** licence and notes that certain Ganga/Brahmaputra basin records are omitted from the public release (available from authors on request). Because our local `Open` subset (`155` gauges) includes `18` gauges whose `Basin` field is `Ganga`, `Ganga - Brahmaputra - Meghna/Barak`, or `NaN`, **do not assume redistribution permission for raw or derived CSVs until the exact downloaded archive and any upstream (e.g., CWC / NWIC / MoJS) terms are independently confirmed.**
- **Redistribution decision (current):**
  - All `4` raw CSVs remain **local and gitignored**.
  - `member2_classification/data/catchment_lookup.csv` (`155` `Privacy == "Open"` gauges, `0` `Restricted` gauges) also remains **local and gitignored** — share with Member 4 only via an **approved private transfer** pending licence verification.
  - No `Privacy == "Restricted"` gauges (`59` in `metadata_indofloods.csv`) appear in `catchment_lookup.csv`, `split_manifest.csv`, `canonical_station_map.csv`, or `test_predictions_frozen.csv`.
