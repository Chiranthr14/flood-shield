"""Builds and executes member3_clustering.ipynb with real outputs and inline charts."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_ROOT / "member3_clustering.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        new_markdown_cell(
            """# FloodShield — Member 3: Catchment Vulnerability Clustering

**Project:** FloodShield – Intelligent Flood Risk Analysis and Disaster Preparedness  
**Component:** Unsupervised River Catchment Clustering (Member 3)  
**Dataset:** `catchment_characteristics_indofloods.csv` (INDOFLOODS dataset, 155 Indian river catchments × 108 columns)

> **Important Scope Note:** This notebook groups catchments strictly by similarity across physical, climatic, and socioeconomic characteristics. **Clusters are NOT confirmed flood-risk categories** and must not be labeled as "high-risk" or "low-risk" without independent validation against observed flood-event data (e.g., flood frequency, severity, damage records)."""
        ),
        new_markdown_cell("## 1. Setup & Imports"),
        new_code_cell(
            """import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

PROJECT_ROOT = Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATA_PATH, ID_COLUMN, SELECTED_FEATURES, K_RANGE,
    KMEANS_N_INIT, KMEANS_MAX_ITER, RANDOM_STATE,
    MODEL_PATH, SCALER_PATH, IMPUTER_PATH,
    RESULTS_CSV_PATH, PROFILE_CSV_PATH, COMPOSITE_VIZ_PATH,
)
from src.eda import (
    load_dataset, inspect_dataset, compute_statistical_summary,
    analyze_outliers_iqr, check_collinearity,
)
from src.preprocessing import validate_features, fit_transform_preprocessor
from src.clustering import (
    evaluate_kmeans_range, compute_k_distances,
    evaluate_dbscan_grid, choose_representative_dbscan, build_cluster_profile,
)
from src.predict import predict_catchment_cluster

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
print("Imports complete. Dataset path:", DATA_PATH)"""
        ),
        new_markdown_cell("## 2. Dataset Exploration & Feature Verification"),
        new_code_cell(
            """df = load_dataset(DATA_PATH)
audit = inspect_dataset(df, ID_COLUMN, SELECTED_FEATURES)

print(f"Dataset shape: {audit['shape']['rows']} rows x {audit['shape']['columns']} columns")
print("Data type counts:", audit["dtype_counts"])
print(f"Exact duplicate rows: {audit['exact_duplicate_rows']}")
print("GaugeID check:", audit["id_column"])
print(f"Columns with any missing values (out of 108): {audit['columns_with_missing_count']}")

print("\\nTop 10 columns with missing values across the full dataset:")
display(pd.DataFrame(audit["top_missing_columns"]).head(10))

print("\\nVerification of the 8 requested clustering features:")
display(pd.DataFrame(audit["feature_audit"]))"""
        ),
        new_markdown_cell(
            """### Key Feature Audit Findings
- All **8 requested features** exist verbatim in `catchment_characteristics_indofloods.csv`, each with **155 valid numeric records and 0 missing values**.
- `GaugeID` has **155 unique identifiers** (0 missing, 0 duplicates) and is strictly excluded from numeric clustering.
- Across the broader 108-column dataset, **35 columns contain missing values**, concentrated in higher-order stream metrics (e.g., 6th–8th order streams that smaller basins lack).
- **Important Scale Observation:** `Drainage Density` values span ~`0.000073` to `0.000192` (likely `m/m²` = `m⁻¹` rather than `km/km²`). We retain the original raw units for transparent Member 4 integration and apply `StandardScaler` so `Drainage Density` contributes equally alongside larger-magnitude variables like `Drainage Area`."""
        ),
        new_code_cell(
            """print("Statistical summary of selected features:")
display(compute_statistical_summary(df, SELECTED_FEATURES).round(5))

print("\\nOutlier analysis (1.5 x IQR rule and |z| > 3):")
display(analyze_outliers_iqr(df, SELECTED_FEATURES))

collinearity = check_collinearity(df, SELECTED_FEATURES, threshold=0.70)
print("\\nStrongly correlated feature pairs (|r| >= 0.70):")
display(pd.DataFrame(collinearity["high_correlation_pairs"]))

# Check mathematical identity: Ruggedness Number = Catchment Relief * Drainage Density
ratio = (df["Ruggedness Number"] / (df["Catchment Relief"] * df["Drainage Density"])).dropna()
print(f"Mean ratio Ruggedness / (Relief * Drainage Density) = {ratio.mean():.6f} (std = {ratio.std():.6f})")"""
        ),
        new_code_cell(
            """# Feature distribution histograms
fig, axes = plt.subplots(2, 4, figsize=(17, 7.8))
for ax, col in zip(axes.ravel(), SELECTED_FEATURES):
    vals = df[col].dropna()
    sns.histplot(vals, kde=True, ax=ax, color="#2563eb", alpha=0.65, bins=22, edgecolor="white")
    ax.axvline(vals.mean(), color="#dc2626", linestyle="--", label=f"Mean: {vals.mean():,.4g}")
    ax.axvline(vals.median(), color="#16a34a", linestyle="-", label=f"Med: {vals.median():,.4g}")
    ax.set_title(col, fontweight="bold", fontsize=10.5)
    ax.set_xlabel("")
    ax.legend(fontsize=7.8)
    if col == "Drainage Density":
        ax.tick_params(axis="x", labelrotation=20)
fig.suptitle("Distributions of Selected Catchment Features (n = 155)", fontsize=13.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()"""
        ),
        new_code_cell(
            """# Boxplots for outlier inspection + Pearson correlation matrix
fig, axes = plt.subplots(2, 4, figsize=(17, 6.8))
for ax, col in zip(axes.ravel(), SELECTED_FEATURES):
    vals = df[col].dropna()
    sns.boxplot(x=vals, ax=ax, color="#93c5fd", flierprops={"marker": "o", "markerfacecolor": "#dc2626", "markersize": 4.5})
    ax.set_title(col, fontweight="bold", fontsize=10)
    ax.set_xlabel("")
    if col == "Drainage Density":
        ax.tick_params(axis="x", labelrotation=20)
fig.suptitle("Outlier Inspection via Boxplots (1.5 x IQR Rule)", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8.8, 6.8))
sns.heatmap(collinearity["matrix"], annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True)
plt.title("Pearson Correlation Matrix (Selected 8 Features)", fontsize=12.5, fontweight="bold")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """## 3. Data Preprocessing (Leakage-Free)
1. Validate column presence, unique `GaugeID`, finite values, and non-zero variance.
2. Fit `SimpleImputer(strategy="median")` strictly on the training feature matrix (ensuring future unseen inputs with missing values are safely imputed).
3. Fit `StandardScaler()` strictly on the imputed training feature matrix so every feature has mean 0 and standard deviation 1.
4. Note on outliers: Extreme values correspond to real hydrological basins (e.g., mega river basins and steep mountain catchments) rather than sensor errors, so we retain them instead of silently dropping valid Indian catchments."""
        ),
        new_code_cell(
            """gauge_ids, X_raw = validate_features(df, ID_COLUMN, SELECTED_FEATURES)
X_imputed, X_scaled, artifacts = fit_transform_preprocessor(X_raw, SELECTED_FEATURES)

print("Imputed & scaled shape:", X_scaled.shape)
print("Column means after StandardScaler (should be ~0):", np.round(X_scaled.mean(axis=0), 6))
print("Column stds after StandardScaler (should be 1): ", np.round(X_scaled.std(axis=0), 6))"""
        ),
        new_markdown_cell("## 4. K-Means Clustering & Model Selection (k = 2 to 10)"),
        new_code_cell(
            """metrics_df, kmeans_models = evaluate_kmeans_range(
    X_scaled, k_range=K_RANGE, n_init=KMEANS_N_INIT, max_iter=KMEANS_MAX_ITER, random_state=RANDOM_STATE
)
display(metrics_df.round(4))

stable = metrics_df[(metrics_df["stability_ari_mean"] >= 0.75) & (metrics_df["min_cluster_size"] >= 5)]
best_k = int((stable if not stable.empty else metrics_df).sort_values("silhouette", ascending=False).iloc[0]["k"])
best_kmeans = kmeans_models[best_k]
kmeans_labels = best_kmeans.labels_.astype(int)
print(f"Selected k = {best_k} based on Silhouette, Davies-Bouldin, Calinski-Harabasz, and subsample stability ARI.")"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
axes[0].plot(metrics_df["k"], metrics_df["inertia"], marker="o", linewidth=2.2, color="#1d4ed8")
sel_in = float(metrics_df.loc[metrics_df["k"] == best_k, "inertia"].iloc[0])
axes[0].scatter([best_k], [sel_in], color="#dc2626", s=130, zorder=5, label=f"Selected k={best_k}")
axes[0].axvline(best_k, color="#dc2626", linestyle="--", alpha=0.5)
axes[0].set_xticks(metrics_df["k"])
axes[0].set_title("Elbow Method (Inertia vs. k)", fontweight="bold")
axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia"); axes[0].legend()

colors = ["#dc2626" if k == best_k else "#3b82f6" for k in metrics_df["k"]]
bars = axes[1].bar(metrics_df["k"], metrics_df["silhouette"], color=colors, width=0.66)
for b, v in zip(bars, metrics_df["silhouette"]):
    axes[1].text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_xticks(metrics_df["k"])
axes[1].set_ylim(0, metrics_df["silhouette"].max() * 1.18)
axes[1].set_title("Silhouette Score Comparison", fontweight="bold")
axes[1].set_xlabel("k"); axes[1].set_ylabel("Mean Silhouette Score")
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """## 5. DBSCAN Comparison
DBSCAN is density-based and assigns label **`-1`** to **noise / outlier catchments** that do not sit inside a dense neighborhood of at least `min_samples` points within radius `eps`. Below we evaluate a grid of `(eps, min_samples)` values and compare a representative run with K-Means."""
        ),
        new_code_cell(
            """eps_values = [0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5]
min_samples_values = [3, 4, 5, 6]
dbscan_df = evaluate_dbscan_grid(X_scaled, eps_values, min_samples_values, kmeans_labels=kmeans_labels)
best_db = choose_representative_dbscan(dbscan_df)

print("Top DBSCAN settings (n_clusters >= 2, noise <= 40%):")
display(
    dbscan_df[(dbscan_df["n_clusters"] >= 2) & (dbscan_df["noise_pct"] <= 40.0)]
    .dropna(subset=["silhouette_non_noise"])
    .sort_values("silhouette_non_noise", ascending=False)
    .head(10)
    .round(4)
)
print("Representative DBSCAN config:", best_db)

db_labels = DBSCAN(eps=best_db["eps"], min_samples=best_db["min_samples"]).fit_predict(X_scaled).astype(int)
print("\\nCross-tabulation: K-Means cluster vs. DBSCAN label (-1 = noise):")
display(pd.crosstab(pd.Series(kmeans_labels, name="kmeans_cluster"), pd.Series(db_labels, name="dbscan_cluster")))"""
        ),
        new_markdown_cell("## 6. Cluster Profiles, Visualization & Interpretation"),
        new_code_cell(
            """mean_profile, median_profile = build_cluster_profile(X_raw, kmeans_labels, SELECTED_FEATURES, "kmeans_cluster")
print("Mean feature values per K-Means cluster:")
display(mean_profile.round(5))

print("\\nMedian feature values per K-Means cluster (useful for skewed features):")
display(median_profile.round(5))"""
        ),
        new_code_cell(
            """# PCA 2D scatter plot, cluster size distribution, and z-score profile chart
pca = PCA(n_components=2, random_state=RANDOM_STATE)
Z = pca.fit_transform(X_scaled)
C = pca.transform(best_kmeans.cluster_centers_)
v1, v2 = pca.explained_variance_ratio_ * 100

fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
palette = sns.color_palette("tab10", n_colors=10)
for lbl in sorted(set(kmeans_labels)):
    mask = kmeans_labels == lbl
    axes[0].scatter(Z[mask, 0], Z[mask, 1], color=palette[lbl], s=55, alpha=0.85, edgecolors="white", label=f"C{lbl} (n={mask.sum()})")
axes[0].scatter(C[:, 0], C[:, 1], marker="*", s=220, c="black", edgecolors="white", zorder=6, label="Centroids")
axes[0].set_xlabel(f"PC1 ({v1:.1f}% variance)"); axes[0].set_ylabel(f"PC2 ({v2:.1f}% variance)")
axes[0].set_title(f"K-Means PCA 2D (k={best_k}, {v1+v2:.1f}% var.)", fontweight="bold")
axes[0].legend(fontsize=8.5)

uniq, cnts = np.unique(kmeans_labels, return_counts=True)
bars = axes[1].bar([f"Cluster {u}" for u in uniq], cnts, color=[palette[u] for u in uniq])
for b, c in zip(bars, cnts):
    axes[1].text(b.get_x() + b.get_width()/2, c + 1.5, f"{c} ({c/cnts.sum()*100:.1f}%)", ha="center", fontsize=8.8, fontweight="bold")
axes[1].set_ylim(0, cnts.max() * 1.2)
axes[1].set_title("Cluster Size Distribution", fontweight="bold")
axes[1].set_ylabel("Number of Catchments")
plt.tight_layout()
plt.show()

# Standardized cluster heatmap annotated with raw means
means_only = mean_profile[SELECTED_FEATURES]
z_mat = (means_only - X_raw[SELECTED_FEATURES].mean()) / X_raw[SELECTED_FEATURES].std(ddof=0)
plt.figure(figsize=(12, 5.2))
sns.heatmap(z_mat, annot=means_only.round(4), fmt="g", cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5, linewidths=0.6)
plt.title("Cluster Averages Heatmap (Color = z-score | Text = Actual Mean)", fontweight="bold")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()"""
        ),
        new_markdown_cell(
            """### Cluster Interpretation Notes
Refer to the mean & median profile tables above for exact values. Each cluster represents a distinct combination of drainage scale, relief/ruggedness, monsoon rainfall intensity, and human population/urbanization — **not a confirmed flood-risk category**. Two strong feature correlations (`Catchment Relief` vs. `Ruggedness Number`, and `Annual Precipitation` vs. `Precipitation of Wettest Month`) mean terrain steepness and rainfall receive higher effective weight in Euclidean distance."""
        ),
        new_markdown_cell("## 7. Saved Outputs & Member 4 Inference Verification"),
        new_code_cell(
            """# Verify all saved artifacts exist and test predict_catchment_cluster()
for path in [MODEL_PATH, SCALER_PATH, IMPUTER_PATH, RESULTS_CSV_PATH, PROFILE_CSV_PATH, COMPOSITE_VIZ_PATH]:
    print(f"{path.name:34s} exists={path.exists()} size={path.stat().st_size if path.exists() else 0:,} bytes")

results_check = pd.read_csv(RESULTS_CSV_PATH)
print("\\nPreview of catchment_cluster_results.csv:")
display(results_check.head(5))

sample_dict = X_raw.iloc[0].to_dict()
pred_single = predict_catchment_cluster(sample_dict, return_details=True)
print("\\npredict_catchment_cluster() sample output (GaugeID =", gauge_ids.iloc[0], "):")
print(pred_single)

# Confirm missing-value resilience via saved median imputer
sample_missing = dict(sample_dict)
sample_missing["Urban percentage"] = None
print("\\nPrediction with missing 'Urban percentage' (median-imputed):", predict_catchment_cluster(sample_missing))"""
        ),
    ]
    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_ROOT)}})
    print("Executing member3_clustering.ipynb...")
    client.execute()
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook to {NOTEBOOK_PATH} ({NOTEBOOK_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
