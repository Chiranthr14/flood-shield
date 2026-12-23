"""Visualization utilities for FloodShield Catchment Vulnerability Clustering."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

# Clean consistent visual theme
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#f9fafb"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["font.size"] = 10

CLUSTER_PALETTE = sns.color_palette("tab10", n_colors=10)
SHORT_NAMES = {
    "Drainage Area": "Drainage\nArea",
    "Catchment Relief": "Catchment\nRelief",
    "Drainage Density": "Drainage\nDensity",
    "Ruggedness Number": "Ruggedness\nNumber",
    "Annual Precipitation": "Annual\nPrecip.",
    "Precipitation of Wettest Month": "Wettest Mo.\nPrecip.",
    "Population Density": "Pop.\nDensity",
    "Urban percentage": "Urban\n(%)",
}


def _fmt_mean(col: str, val: float) -> str:
    """Format raw feature mean cleanly for heatmap annotations."""
    if col == "Drainage Density":
        return f"{val:.5f}"
    if col == "Ruggedness Number":
        return f"{val:.3f}"
    if col in ("Drainage Area", "Catchment Relief", "Annual Precipitation", "Precipitation of Wettest Month"):
        return f"{val:,.0f}"
    return f"{val:,.1f}"


def plot_feature_distributions(
    df_features: pd.DataFrame,
    selected_features: list[str],
    out_path: Path,
) -> None:
    """Plot 2x4 histogram + KDE distributions with mean and median lines."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes = axes.ravel()
    for ax, col in zip(axes, selected_features):
        vals = df_features[col].dropna()
        sns.histplot(vals, kde=True, ax=ax, color="#2563eb", alpha=0.65, bins=22, edgecolor="white")
        mean_v, med_v = vals.mean(), vals.median()
        ax.axvline(mean_v, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Mean: {mean_v:,.4g}")
        ax.axvline(med_v, color="#16a34a", linestyle="-", linewidth=1.5, label=f"Med: {med_v:,.4g}")
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8, loc="upper right", frameon=True)
        if col == "Drainage Density":
            ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle(
        "Distributions of the 8 Selected Catchment Features (n = 155)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_boxplots(
    df_features: pd.DataFrame,
    selected_features: list[str],
    out_path: Path,
) -> None:
    """Plot 2x4 boxplots to highlight IQR outliers across all 8 features."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    axes = axes.ravel()
    for ax, col in zip(axes, selected_features):
        vals = df_features[col].dropna()
        sns.boxplot(x=vals, ax=ax, color="#93c5fd", flierprops={"marker": "o", "markerfacecolor": "#dc2626", "markersize": 5})
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        n_out = int(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).sum())
        ax.set_title(f"{col}\n(IQR outliers: {n_out})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        if col == "Drainage Density":
            ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle(
        "Outlier Analysis via Boxplots (1.5 × IQR Fences)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, out_path: Path) -> None:
    """Plot annotated Pearson correlation heatmap for selected features."""
    labels = [SHORT_NAMES.get(c, c).replace("\n", " ") for c in corr_matrix.columns]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of Selected Features", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_elbow_curve(metrics_df: pd.DataFrame, selected_k: int, out_path: Path) -> None:
    """Plot the K-Means Elbow Method curve (Inertia vs k)."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(metrics_df["k"], metrics_df["inertia"], marker="o", linewidth=2.3, color="#1d4ed8", markersize=7)
    row = metrics_df[metrics_df["k"] == selected_k].iloc[0]
    ax.scatter([selected_k], [row["inertia"]], color="#dc2626", s=140, zorder=5, label=f"Selected k = {selected_k}")
    ax.axvline(selected_k, color="#dc2626", linestyle="--", alpha=0.55)
    ax.annotate(
        f"k={selected_k}\nInertia={row['inertia']:.1f}",
        xy=(selected_k, row["inertia"]),
        xytext=(selected_k + 0.35, row["inertia"] + 65),
        fontsize=9.5,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
    )
    ax.set_xticks(metrics_df["k"])
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=11)
    ax.set_title("K-Means Elbow Method (Standardized Features)", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_silhouette_comparison(metrics_df: pd.DataFrame, selected_k: int, out_path: Path) -> None:
    """Plot Silhouette Score across candidate k values."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    colors = ["#dc2626" if k == selected_k else "#3b82f6" for k in metrics_df["k"]]
    bars = ax.bar(metrics_df["k"], metrics_df["silhouette"], color=colors, edgecolor="white", width=0.68)
    ax.plot(metrics_df["k"], metrics_df["silhouette"], color="#1e3a8a", marker="o", linewidth=1.6, alpha=0.8)
    for bar, val in zip(bars, metrics_df["silhouette"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.008,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_xticks(metrics_df["k"])
    ax.set_ylim(0, metrics_df["silhouette"].max() * 1.18)
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Mean Silhouette Score", fontsize=11)
    ax.set_title(f"K-Means Silhouette Score Comparison (Selected k = {selected_k})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_metrics_summary(metrics_df: pd.DataFrame, selected_k: int, out_path: Path) -> None:
    """Plot 2x2 summary of Inertia, Silhouette, Davies-Bouldin, and Calinski-Harabasz + ARI."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    specs = [
        ("inertia", "Inertia (Lower = Tighter)", "#1d4ed8"),
        ("silhouette", "Silhouette Score (Higher = Better)", "#059669"),
        ("davies_bouldin", "Davies-Bouldin Index (Lower = Better)", "#d97706"),
        ("calinski_harabasz", "Calinski-Harabasz Score (Higher = Better)", "#7c3aed"),
    ]
    for ax, (col, title, color) in zip(axes.ravel(), specs):
        ax.plot(metrics_df["k"], metrics_df[col], marker="o", linewidth=2.1, color=color)
        sel_val = float(metrics_df.loc[metrics_df["k"] == selected_k, col].iloc[0])
        ax.scatter([selected_k], [sel_val], color="#dc2626", s=120, zorder=5, label=f"k = {selected_k} ({sel_val:.3f})")
        ax.axvline(selected_k, color="#dc2626", linestyle="--", alpha=0.45)
        ax.set_xticks(metrics_df["k"])
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=9, frameon=True)
    fig.suptitle("K-Means Model Selection Metrics (k = 2 to 10)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_dbscan_comparison(
    X_scaled: np.ndarray,
    k_distances: np.ndarray,
    dbscan_df: pd.DataFrame,
    dbscan_labels: np.ndarray,
    best_db_cfg: dict,
    out_path: Path,
) -> None:
    """Plot k-distance graph, DBSCAN sensitivity across eps, and 2D PCA DBSCAN view."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel 1: Sorted k-distance plot
    axes[0].plot(k_distances, color="#2563eb", linewidth=2)
    axes[0].axhline(best_db_cfg["eps"], color="#dc2626", linestyle="--", label=f"Selected eps = {best_db_cfg['eps']}")
    axes[0].set_title(f"Sorted {best_db_cfg['min_samples']}-NN Distance Plot", fontweight="bold")
    axes[0].set_xlabel("Catchments (sorted)")
    axes[0].set_ylabel("Euclidean Distance (scaled space)")
    axes[0].legend(frameon=True)

    # Panel 2: Clusters & noise count vs eps for selected min_samples
    sub = dbscan_df[dbscan_df["min_samples"] == best_db_cfg["min_samples"]].sort_values("eps")
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    l1 = ax2.plot(sub["eps"], sub["n_clusters"], marker="o", color="#059669", linewidth=2, label="Non-noise Clusters")
    l2 = ax2_twin.plot(sub["eps"], sub["n_noise"], marker="s", color="#dc2626", linestyle="--", linewidth=2, label="Noise Points (-1)")
    ax2.axvline(best_db_cfg["eps"], color="#6b7280", linestyle=":", alpha=0.8)
    ax2.set_title(f"DBSCAN Sensitivity (min_samples = {best_db_cfg['min_samples']})", fontweight="bold")
    ax2.set_xlabel("eps")
    ax2.set_ylabel("Number of Clusters", color="#059669")
    ax2_twin.set_ylabel("Noise Points (label = -1)", color="#dc2626")
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.5, frameon=True)

    # Panel 3: PCA 2D scatter for chosen DBSCAN run
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_scaled)
    unique_labels = sorted(set(dbscan_labels))
    for lbl in unique_labels:
        mask = dbscan_labels == lbl
        if lbl == -1:
            axes[2].scatter(
                Z[mask, 0],
                Z[mask, 1],
                c="#111827",
                marker="x",
                s=58,
                linewidths=1.4,
                label=f"Noise (-1): n={mask.sum()}",
                zorder=4,
            )
        else:
            axes[2].scatter(
                Z[mask, 0],
                Z[mask, 1],
                color=CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)],
                s=55,
                alpha=0.82,
                edgecolors="white",
                linewidths=0.4,
                label=f"Cluster {lbl}: n={mask.sum()}",
            )
    axes[2].set_title(
        f"DBSCAN PCA View (eps={best_db_cfg['eps']}, min_s={best_db_cfg['min_samples']})",
        fontweight="bold",
    )
    axes[2].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)")
    axes[2].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)")
    axes[2].legend(fontsize=8.5, loc="best", frameon=True)

    fig.suptitle("DBSCAN Comparison & Noise (-1) Identification", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pca_clusters(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    centroids_scaled: np.ndarray,
    out_path: Path,
    cluster_names: dict[int, str] | None = None,
) -> tuple[float, float]:
    """Plot PCA 2D scatter of K-Means clusters with projected centroids."""
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_scaled)
    C = pca.transform(centroids_scaled)
    var1, var2 = float(pca.explained_variance_ratio_[0] * 100), float(pca.explained_variance_ratio_[1] * 100)

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for lbl in sorted(set(labels)):
        mask = labels == lbl
        name = f"Cluster {lbl}" if not cluster_names else f"C{lbl}: {cluster_names[lbl]}"
        ax.scatter(
            Z[mask, 0],
            Z[mask, 1],
            color=CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)],
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
            label=f"{name} (n={mask.sum()})",
        )
    ax.scatter(
        C[:, 0],
        C[:, 1],
        marker="*",
        s=260,
        c="#111827",
        edgecolors="white",
        linewidths=0.9,
        zorder=6,
        label="Cluster Centroids",
    )
    for i, (cx, cy) in enumerate(C):
        ax.annotate(f"C{i}", (cx, cy), xytext=(6, 6), textcoords="offset points", fontsize=9.5, fontweight="bold")

    ax.set_xlabel(f"Principal Component 1 ({var1:.1f}% variance explained)", fontsize=11)
    ax.set_ylabel(f"Principal Component 2 ({var2:.1f}% variance explained)", fontsize=11)
    ax.set_title(
        f"K-Means Catchment Clusters in PCA 2D Space ({var1 + var2:.1f}% Total Variance)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=8.8, loc="best", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return var1, var2


def plot_cluster_sizes(labels: np.ndarray, out_path: Path) -> None:
    """Plot bar chart of catchment counts per K-Means cluster."""
    unique, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    colors = [CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)] for lbl in unique]
    bars = ax.bar([f"Cluster {lbl}" for lbl in unique], counts, color=colors, edgecolor="white", width=0.62)
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 1.5,
            f"{cnt}\n({cnt/total*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Number of Catchments", fontsize=11)
    ax.set_title(f"K-Means Cluster Size Distribution (n = {total})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_feature_profile(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    selected_features: list[str],
    out_path: Path,
) -> None:
    """Plot standardized (z-score) mean feature profile line chart for each cluster."""
    df_z = pd.DataFrame(X_scaled, columns=selected_features)
    df_z["cluster"] = labels
    prof_z = df_z.groupby("cluster")[selected_features].mean()

    x = np.arange(len(selected_features))
    x_labels = [SHORT_NAMES.get(c, c) for c in selected_features]

    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.axhline(0, color="#374151", linestyle="--", linewidth=1.2, alpha=0.8, label="Dataset Mean (z = 0)")
    for lbl in prof_z.index:
        cnt = int((labels == lbl).sum())
        ax.plot(
            x,
            prof_z.loc[lbl].values,
            marker="o",
            linewidth=2.3,
            markersize=7,
            color=CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)],
            label=f"Cluster {lbl} (n={cnt})",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.8)
    ax.set_ylabel("Mean Standardized Value (z-score)", fontsize=11)
    ax.set_title("Standardized Feature Profiles by K-Means Cluster", fontsize=13, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=9.2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_heatmap(
    mean_profile: pd.DataFrame,
    X_raw: pd.DataFrame,
    selected_features: list[str],
    out_path: Path,
) -> None:
    """Plot cluster-averages heatmap colored by z-score, annotated with raw means."""
    means_only = mean_profile[selected_features]
    # Standardize using full dataset mean & std so colors are directly comparable across features
    z_matrix = (means_only - X_raw[selected_features].mean()) / X_raw[selected_features].std(ddof=0)

    annot_labels = np.empty(means_only.shape, dtype=object)
    for i in range(means_only.shape[0]):
        for j, col in enumerate(selected_features):
            annot_labels[i, j] = _fmt_mean(col, float(means_only.iloc[i, j]))

    row_labels = [
        f"Cluster {idx} (n={int(mean_profile.loc[idx, 'catchment_count'])})"
        for idx in means_only.index
    ]
    col_labels = [SHORT_NAMES.get(c, c).replace("\n", " ") for c in selected_features]

    fig, ax = plt.subplots(figsize=(12.2, max(4.8, 0.9 * len(row_labels) + 1.8)))
    sns.heatmap(
        z_matrix,
        annot=annot_labels,
        fmt="",
        cmap="RdBu_r",
        center=0,
        vmin=-2.5,
        vmax=2.5,
        linewidths=0.8,
        linecolor="white",
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar_kws={"label": "Relative z-score vs. Dataset Mean"},
        ax=ax,
    )
    ax.set_title(
        "Heatmap of Cluster Averages (Colors: Standardized z-score | Text: Actual Mean Value)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_composite_dashboard(
    X_raw: pd.DataFrame,
    X_scaled: np.ndarray,
    metrics_df: pd.DataFrame,
    selected_k: int,
    kmeans_labels: np.ndarray,
    centroids_scaled: np.ndarray,
    dbscan_labels: np.ndarray,
    best_db_cfg: dict,
    mean_profile: pd.DataFrame,
    selected_features: list[str],
    out_path: Path,
) -> None:
    """Create the single required composite visual: cluster_visualization.png (2x3 dashboard)."""
    fig = plt.figure(figsize=(19, 11.5))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.28)

    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_scaled)
    C = pca.transform(centroids_scaled)
    v1, v2 = pca.explained_variance_ratio_[0] * 100, pca.explained_variance_ratio_[1] * 100

    # 1. PCA 2D K-Means scatter
    ax1 = fig.add_subplot(gs[0, 0])
    for lbl in sorted(set(kmeans_labels)):
        mask = kmeans_labels == lbl
        ax1.scatter(
            Z[mask, 0], Z[mask, 1],
            color=CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)],
            s=42, alpha=0.85, edgecolors="white", linewidths=0.4,
            label=f"C{lbl} (n={mask.sum()})",
        )
    ax1.scatter(C[:, 0], C[:, 1], marker="*", s=190, c="#111827", edgecolors="white", linewidths=0.8, zorder=6)
    ax1.set_title(f"K-Means PCA 2D (k={selected_k}, {v1+v2:.1f}% var.)", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({v1:.1f}%)")
    ax1.set_ylabel(f"PC2 ({v2:.1f}%)")
    ax1.legend(fontsize=8, loc="best", frameon=True, ncol=2)

    # 2. Elbow curve
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(metrics_df["k"], metrics_df["inertia"], marker="o", linewidth=2, color="#1d4ed8")
    sel_inertia = float(metrics_df.loc[metrics_df["k"] == selected_k, "inertia"].iloc[0])
    ax2.scatter([selected_k], [sel_inertia], color="#dc2626", s=120, zorder=5, label=f"Selected k={selected_k}")
    ax2.axvline(selected_k, color="#dc2626", linestyle="--", alpha=0.5)
    ax2.set_xticks(metrics_df["k"])
    ax2.set_title("Elbow Method (Inertia vs. k)", fontweight="bold")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Inertia")
    ax2.legend(fontsize=8.5, frameon=True)

    # 3. Silhouette comparison
    ax3 = fig.add_subplot(gs[0, 2])
    cols_bar = ["#dc2626" if k == selected_k else "#3b82f6" for k in metrics_df["k"]]
    bars = ax3.bar(metrics_df["k"], metrics_df["silhouette"], color=cols_bar, width=0.66)
    for bar, val in zip(bars, metrics_df["silhouette"]):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax3.set_xticks(metrics_df["k"])
    ax3.set_ylim(0, metrics_df["silhouette"].max() * 1.18)
    ax3.set_title("Silhouette Score Comparison", fontweight="bold")
    ax3.set_xlabel("k")
    ax3.set_ylabel("Mean Silhouette Score")

    # 4. Cluster size distribution
    ax4 = fig.add_subplot(gs[1, 0])
    uniq, cnts = np.unique(kmeans_labels, return_counts=True)
    b4 = ax4.bar([f"C{u}" for u in uniq], cnts, color=[CLUSTER_PALETTE[u % len(CLUSTER_PALETTE)] for u in uniq], width=0.62)
    for bar, c in zip(b4, cnts):
        ax4.text(bar.get_x() + bar.get_width() / 2, c + 1.5, f"{c}\n({c/cnts.sum()*100:.1f}%)", ha="center", va="bottom", fontsize=8.3)
    ax4.set_ylim(0, cnts.max() * 1.24)
    ax4.set_title("K-Means Cluster Sizes", fontweight="bold")
    ax4.set_ylabel("Catchment Count")

    # 5. DBSCAN PCA 2D scatter
    ax5 = fig.add_subplot(gs[1, 1])
    for lbl in sorted(set(dbscan_labels)):
        mask = dbscan_labels == lbl
        if lbl == -1:
            ax5.scatter(Z[mask, 0], Z[mask, 1], c="#111827", marker="x", s=48, linewidths=1.3, label=f"Noise -1 (n={mask.sum()})", zorder=4)
        else:
            ax5.scatter(Z[mask, 0], Z[mask, 1], color=CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)], s=42, alpha=0.82, edgecolors="white", linewidths=0.35, label=f"DB {lbl} (n={mask.sum()})")
    ax5.set_title(f"DBSCAN PCA 2D (eps={best_db_cfg['eps']}, min_s={best_db_cfg['min_samples']})", fontweight="bold")
    ax5.set_xlabel(f"PC1 ({v1:.1f}%)")
    ax5.set_ylabel(f"PC2 ({v2:.1f}%)")
    ax5.legend(fontsize=8, loc="best", frameon=True)

    # 6. Heatmap of cluster averages (z-score color + raw mean text)
    ax6 = fig.add_subplot(gs[1, 2])
    means_only = mean_profile[selected_features]
    z_mat = (means_only - X_raw[selected_features].mean()) / X_raw[selected_features].std(ddof=0)
    annot = np.empty(means_only.shape, dtype=object)
    for i in range(means_only.shape[0]):
        for j, col in enumerate(selected_features):
            annot[i, j] = _fmt_mean(col, float(means_only.iloc[i, j]))
    short_cols = [SHORT_NAMES.get(c, c).replace("\n", " ") for c in selected_features]
    row_lbls = [f"C{i} ({int(mean_profile.loc[i, 'catchment_count'])})" for i in means_only.index]
    sns.heatmap(
        z_mat, annot=annot, fmt="", cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
        linewidths=0.6, linecolor="white", xticklabels=short_cols, yticklabels=row_lbls,
        annot_kws={"size": 7.1}, cbar_kws={"label": "z-score", "shrink": 0.85}, ax=ax6,
    )
    ax6.set_title("Cluster Averages Heatmap (z-score color)", fontweight="bold")
    ax6.tick_params(axis="x", rotation=32, labelsize=8)
    ax6.tick_params(axis="y", rotation=0, labelsize=8.5)

    fig.suptitle(
        "FloodShield — Indian River Catchment Clustering Dashboard (n = 155, 8 Standardized Features)",
        fontsize=15.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Clusters reflect similarity in physical, climatic, and demographic characteristics — not validated flood-risk labels.",
        ha="center",
        fontsize=9.5,
        style="italic",
        color="#4b5563",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
