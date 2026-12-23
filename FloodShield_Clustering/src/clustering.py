"""K-Means and DBSCAN clustering evaluation, stability testing, and selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def evaluate_kmeans_range(
    X_scaled: np.ndarray,
    k_range: list[int],
    n_init: int = 50,
    max_iter: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    """Run K-Means across candidate k values and compute internal validation metrics."""
    rows = []
    models: dict[int, KMeans] = {}

    for k in k_range:
        km = KMeans(
            n_clusters=k,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )
        labels = km.fit_predict(X_scaled)
        models[k] = km

        sil = float(silhouette_score(X_scaled, labels))
        dbi = float(davies_bouldin_score(X_scaled, labels))
        chi = float(calinski_harabasz_score(X_scaled, labels))

        # Cluster size balance stats
        _, counts = np.unique(labels, return_counts=True)

        # Subsample stability: mean ARI across 20 80%-subsamples compared to full fit
        rng = np.random.default_rng(random_state)
        n_samples = X_scaled.shape[0]
        ari_scores = []
        for _ in range(20):
            idx = rng.choice(n_samples, size=int(0.8 * n_samples), replace=False)
            km_sub = KMeans(n_clusters=k, n_init=20, max_iter=300, random_state=int(rng.integers(0, 10000)))
            sub_labels = km_sub.fit_predict(X_scaled[idx])
            ari_scores.append(float(adjusted_rand_score(labels[idx], sub_labels)))

        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": sil,
                "davies_bouldin": dbi,
                "calinski_harabasz": chi,
                "min_cluster_size": int(counts.min()),
                "max_cluster_size": int(counts.max()),
                "stability_ari_mean": float(np.mean(ari_scores)),
                "stability_ari_std": float(np.std(ari_scores)),
                "n_iter": int(km.n_iter_),
            }
        )

    metrics_df = pd.DataFrame(rows)
    return metrics_df, models


def compute_k_distances(X_scaled: np.ndarray, k: int = 5) -> np.ndarray:
    """Compute sorted distances to the k-th nearest neighbor for DBSCAN eps selection."""
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    return np.sort(distances[:, -1])


def evaluate_dbscan_grid(
    X_scaled: np.ndarray,
    eps_values: list[float],
    min_samples_values: list[int],
    kmeans_labels: np.ndarray | None = None,
) -> pd.DataFrame:
    """Grid-search DBSCAN (eps, min_samples) and record cluster/noise statistics."""
    rows = []
    n_total = X_scaled.shape[0]

    for min_s in min_samples_values:
        for eps in eps_values:
            db = DBSCAN(eps=eps, min_samples=min_s)
            labels = db.fit_predict(X_scaled)
            unique_labels = sorted(set(labels))
            non_noise_labels = [lbl for lbl in unique_labels if lbl != -1]
            n_clusters = len(non_noise_labels)
            n_noise = int((labels == -1).sum())
            noise_pct = n_noise / n_total * 100

            non_noise_mask = labels != -1
            n_clustered = int(non_noise_mask.sum())

            # Silhouette score is only meaningful with >=2 non-noise clusters and enough points
            if n_clusters >= 2 and n_clustered > n_clusters:
                sil_non_noise = float(silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask]))
            else:
                sil_non_noise = np.nan

            # Optional agreement vs K-Means on non-noise points
            ari_vs_km = np.nan
            if kmeans_labels is not None and n_clusters >= 2 and n_clustered >= 2:
                ari_vs_km = float(adjusted_rand_score(kmeans_labels[non_noise_mask], labels[non_noise_mask]))

            rows.append(
                {
                    "eps": float(eps),
                    "min_samples": int(min_s),
                    "n_clusters": int(n_clusters),
                    "n_noise": n_noise,
                    "noise_pct": round(noise_pct, 2),
                    "n_clustered": n_clustered,
                    "silhouette_non_noise": sil_non_noise,
                    "ari_vs_kmeans_non_noise": ari_vs_km,
                }
            )

    return pd.DataFrame(rows)


def choose_representative_dbscan(dbscan_df: pd.DataFrame) -> dict[str, Any]:
    """Select the most informative DBSCAN setting for direct comparison with K-Means.

    Criteria: at least 2 real clusters, <= 40% noise, ranked by silhouette on
    non-noise observations (with coverage tie-breaker).
    """
    candidates = dbscan_df[(dbscan_df["n_clusters"] >= 2) & (dbscan_df["noise_pct"] <= 40.0)].dropna(
        subset=["silhouette_non_noise"]
    )
    if candidates.empty:
        candidates = dbscan_df[dbscan_df["n_clusters"] >= 2].dropna(subset=["silhouette_non_noise"])
    if candidates.empty:
        # Fallback: setting with least noise among those with >=1 cluster
        fallback = dbscan_df[dbscan_df["n_clusters"] >= 1].sort_values(["noise_pct", "eps"])
        best_row = fallback.iloc[0] if not fallback.empty else dbscan_df.iloc[0]
    else:
        best_row = candidates.sort_values(
            ["silhouette_non_noise", "n_clustered"], ascending=[False, False]
        ).iloc[0]

    return {
        "eps": float(best_row["eps"]),
        "min_samples": int(best_row["min_samples"]),
        "n_clusters": int(best_row["n_clusters"]),
        "n_noise": int(best_row["n_noise"]),
        "noise_pct": float(best_row["noise_pct"]),
        "n_clustered": int(best_row["n_clustered"]),
        "silhouette_non_noise": (
            None if pd.isna(best_row["silhouette_non_noise"]) else float(best_row["silhouette_non_noise"])
        ),
        "ari_vs_kmeans_non_noise": (
            None if pd.isna(best_row["ari_vs_kmeans_non_noise"]) else float(best_row["ari_vs_kmeans_non_noise"])
        ),
    }


def build_cluster_profile(
    df_features: pd.DataFrame,
    labels: np.ndarray,
    selected_features: list[str],
    label_col: str = "kmeans_cluster",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-cluster mean (saved to cluster_profile.csv) and median tables."""
    tmp = df_features[selected_features].copy()
    tmp[label_col] = labels

    mean_profile = tmp.groupby(label_col)[selected_features].mean()
    mean_profile.insert(0, "catchment_count", tmp.groupby(label_col).size())
    mean_profile.insert(1, "pct_of_total", (mean_profile["catchment_count"] / len(tmp) * 100).round(2))

    median_profile = tmp.groupby(label_col)[selected_features].median()
    median_profile.insert(0, "catchment_count", tmp.groupby(label_col).size())
    return mean_profile, median_profile
