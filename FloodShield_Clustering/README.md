# FloodShield — Member 3: Catchment Vulnerability Clustering

**Project:** FloodShield – Intelligent Flood Risk Analysis and Disaster Preparedness  
**Component Owner:** Member 3 (Unsupervised Catchment Clustering)  
**Dataset:** `catchment_characteristics_indofloods.csv` (155 Indian river catchments × 108 columns)

> **Scientific Caution:** Clusters produced by this module reflect similarity in **geographical, hydrological, climatic, and socioeconomic characteristics**. They are **not** confirmed flood-risk categories and must not be displayed as "High Risk" or "Low Risk" without independent validation against observed flood-event records (e.g., flood frequency, stage exceedance, or damage history).

---

## Project Structure

```text
floodshield_clustering/
├── data/
│   └── catchment_characteristics_indofloods.csv
├── src/
│   ├── __init__.py
│   ├── config.py                  # Paths, ordered feature schema, hyperparameters
│   ├── eda.py                     # Dataset audit, stats, IQR/z-score outliers, collinearity
│   ├── preprocessing.py           # Feature validation, median imputation, StandardScaler
│   ├── clustering.py              # K-Means sweep (k=2..10), stability ARI, DBSCAN grid
│   ├── visualization.py           # 11 individual charts + 2x3 composite dashboard
│   └── predict.py                 # Reusable predict_catchment_cluster() for Member 4
├── figures/                       # Individual high-resolution PNG charts
│   ├── feature_distributions.png
│   ├── feature_boxplots_outliers.png
│   ├── correlation_heatmap.png
│   ├── elbow_curve.png
│   ├── silhouette_comparison.png
│   ├── kmeans_metrics_summary.png
│   ├── dbscan_comparison.png
│   ├── pca_clusters.png
│   ├── cluster_size_distribution.png
│   ├── cluster_feature_profile.png
│   └── cluster_heatmap.png
├── run_pipeline.py                # End-to-end training & artifact generation script
├── build_notebook.py              # Generates and executes member3_clustering.ipynb
├── member3_clustering.ipynb       # Executed Jupyter notebook with outputs & plots
├── clustering_model.joblib        # Saved KMeans(n_clusters=6) model
├── scaler.joblib                  # Saved StandardScaler (fit on training data only)
├── imputer.joblib                 # Saved SimpleImputer(strategy='median')
├── catchment_cluster_results.csv  # GaugeID + 8 features + kmeans_cluster + dbscan_cluster
├── cluster_profile.csv            # Per-cluster counts, percentages, and feature means
├── cluster_visualization.png      # Composite 2x3 clustering dashboard
├── analysis_summary.json          # Exact computed metrics & audit metadata
├── requirements.txt
├── README.md
└── PRESENTATION_GUIDE.md          # Hackathon explanation + 10 judge Q&As
```

---

## Quick Setup & Execution

```bash
cd floodshield_clustering
pip install -r requirements.txt

# 1. Run full modular clustering pipeline
python3 run_pipeline.py

# 2. (Optional) Rebuild and re-execute the Jupyter notebook
python3 build_notebook.py

# 3. Smoke-test the reusable prediction helper
python3 src/predict.py
```

---

## Key Verified Results Summary

- **Dataset:** 155 catchments × 108 columns, 0 exact duplicates, 155 unique `GaugeID`s (never used as a numeric feature).
- **Selected Features:** All 8 requested features exist with 155 valid numeric values and 0 missing entries.
  - Scale finding: `Drainage Density` spans `0.0000733` to `0.0001922` (likely `m⁻¹`, i.e. `m/m²`), making `StandardScaler` essential.
  - Collinearity finding: `Catchment Relief` ↔ `Ruggedness Number` (`r = 0.9929`, mathematically coupled since `Ruggedness Number = Relief × Drainage Density`) and `Annual Precipitation` ↔ `Precipitation of Wettest Month` (`r = 0.9466`).
- **Selected K-Means Model:** **`k = 6`** (`n_init=50`, `random_state=42`):
  - Inertia: `393.52`
  - Silhouette Score: **`0.4162`** (highest across `k = 2..10`)
  - Davies-Bouldin Index: **`0.8107`** (lowest/best across `k = 2..10`)
  - Calinski-Harabasz Score: **`64.10`** (highest/best across `k = 2..10`)
  - Subsample Stability (20×80% ARI): **`0.8772 ± 0.1024`**
- **DBSCAN Comparison (`eps = 1.8`, `min_samples = 3`):**
  - Clusters found: `2` dense clusters (`n = 139` and `n = 5`)
  - Noise points (`label = -1`): `11` (`7.10%`) — notably flags all 5 tiny low-drainage-density basins (K-Means Cluster 4) plus 2 extreme mountain basins and 4 other peripheral catchments.
  - Non-noise Silhouette Score: `0.5959`

---

## Member 4 Integration Guide (Streamlit App)

### Exact Feature Names & Order (8 Numeric Features)

Do **not** pass `GaugeID` to the model. Pass inputs either as a `dict`/`DataFrame` keyed by these exact strings or as a list/array in this **exact order**:

| Index | Exact Column Name | Observed Range (INDOFLOODS) | Median (Imputer Fallback) |
|------:|-------------------|-----------------------------|---------------------------|
| 0 | `Drainage Area` | `24.71` – `305,683.81` | `4,400.07` |
| 1 | `Catchment Relief` | `4.00` – `7,735.00` | `1,006.00` |
| 2 | `Drainage Density` | `0.000073` – `0.000192` | `0.000159` |
| 3 | `Ruggedness Number` | `0.00054` – `1.21819` | `0.15857` |
| 4 | `Annual Precipitation` | `588.62` – `6,177.07` | `1,364.91` |
| 5 | `Precipitation of Wettest Month` | `132.22` – `2,212.07` | `342.48` |
| 6 | `Population Density` | `20.62` – `1,913.90` | `322.54` |
| 7 | `Urban percentage` | `0.00` – `64.71` | `12.64` |

*(Note: Keep `Drainage Density` in the dataset's raw unit scale `~0.00007–0.00019`, matching `catchment_characteristics_indofloods.csv`.)*

### Example Streamlit Snippet

```python
import streamlit as st
from src.predict import predict_catchment_cluster

st.subheader("Catchment Profile Classifier (Member 3)")

inputs = {
    "Drainage Area": st.number_input("Drainage Area", min_value=0.0, value=4400.0),
    "Catchment Relief": st.number_input("Catchment Relief", min_value=0.0, value=1006.0),
    "Drainage Density": st.number_input("Drainage Density (raw scale)", min_value=0.0, value=0.00016, format="%.6f"),
    "Ruggedness Number": st.number_input("Ruggedness Number", min_value=0.0, value=0.16, format="%.4f"),
    "Annual Precipitation": st.number_input("Annual Precipitation", min_value=0.0, value=1365.0),
    "Precipitation of Wettest Month": st.number_input("Precipitation of Wettest Month", min_value=0.0, value=342.5),
    "Population Density": st.number_input("Population Density", min_value=0.0, value=322.5),
    "Urban percentage": st.number_input("Urban percentage (%)", min_value=0.0, max_value=100.0, value=12.6),
}

if st.button("Assign Catchment Cluster"):
    result = predict_catchment_cluster(inputs, return_details=True)
    st.success(f"Assigned Catchment Cluster: Cluster {result['cluster']}")
    st.write("Distances to Cluster Centroids:", result["distances_to_centroids"])
    st.caption(result["note"])
```

The function accepts a `dict`, `pandas.Series`, `pandas.DataFrame`, `list`/`tuple`, or 1D/2D `numpy.ndarray`, safely imputes missing values (`None`/`np.nan`) with `imputer.joblib`, scales with `scaler.joblib`, and returns the cluster assignment from `clustering_model.joblib`.

---

## Disclaimer & Limitations

1. **No target validation yet:** This is unsupervised clustering; clusters describe physical/climatic/socioeconomic similarity only.
2. **Sample size:** `n = 155` catchments; three specialized clusters contain `5–7` catchments each.
3. **Collinearity:** Relief/Ruggedness (`r = 0.99`) and Annual/Wettest-Month Precipitation (`r = 0.95`) increase effective weight on topography and rainfall in Euclidean space.
4. **Skewness:** Features such as `Drainage Area` (skew `3.98`) and `Catchment Relief` (skew `3.45`) are right-skewed; log transforms can be explored in future iterations.
