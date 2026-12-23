"""Central configuration for the FloodShield Catchment Clustering pipeline."""

from pathlib import Path

# Project directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "catchment_characteristics_indofloods.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Required deliverable paths (placed in project root for easy discovery & integration)
MODEL_PATH = PROJECT_ROOT / "clustering_model.joblib"
SCALER_PATH = PROJECT_ROOT / "scaler.joblib"
IMPUTER_PATH = PROJECT_ROOT / "imputer.joblib"
RESULTS_CSV_PATH = PROJECT_ROOT / "catchment_cluster_results.csv"
PROFILE_CSV_PATH = PROJECT_ROOT / "cluster_profile.csv"
COMPOSITE_VIZ_PATH = PROJECT_ROOT / "cluster_visualization.png"
SUMMARY_JSON_PATH = PROJECT_ROOT / "analysis_summary.json"
NOTEBOOK_PATH = PROJECT_ROOT / "member3_clustering.ipynb"

# Identifier column (never used as a numeric clustering feature)
ID_COLUMN = "GaugeID"

# Exact ordered list of the 8 selected catchment features.
# IMPORTANT: Member 4 (Streamlit app) must pass features in this exact order
# or as a dictionary / DataFrame keyed by these exact column names.
SELECTED_FEATURES = [
    "Drainage Area",
    "Catchment Relief",
    "Drainage Density",
    "Ruggedness Number",
    "Annual Precipitation",
    "Precipitation of Wettest Month",
    "Population Density",
    "Urban percentage",
]

# Human-readable short labels and units inferred from dataset inspection
FEATURE_LABELS = {
    "Drainage Area": "Drainage Area (km²)*",
    "Catchment Relief": "Catchment Relief (m)*",
    "Drainage Density": "Drainage Density (m⁻¹)*",
    "Ruggedness Number": "Ruggedness Number (unitless)*",
    "Annual Precipitation": "Annual Precipitation (mm)*",
    "Precipitation of Wettest Month": "Wettest Month Precip. (mm)*",
    "Population Density": "Population Density (ppl/km²)*",
    "Urban percentage": "Urban Percentage (%)",
}

# Reproducibility and clustering search configuration
RANDOM_STATE = 42
K_RANGE = list(range(2, 11))
KMEANS_N_INIT = 50
KMEANS_MAX_ITER = 500
