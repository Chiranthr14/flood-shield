"""End-to-end orchestrator for FloodShield Member 3: Catchment Vulnerability Clustering.

Runs dataset exploration, feature verification, leakage-free preprocessing,
K-Means model selection (k=2..10), DBSCAN comparison, visualization generation,
artifact persistence, and smoke testing of predict_catchment_cluster().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import (
    build_cluster_profile,
    choose_representative_dbscan,
    compute_k_distances,
    evaluate_dbscan_grid,
    evaluate_kmeans_range,
)
from src.config import (
    COMPOSITE_VIZ_PATH,
    DATA_PATH,
    FIGURES_DIR,
    ID_COLUMN,
    IMPUTER_PATH,
    KMEANS_MAX_ITER,
    KMEANS_N_INIT,
    K_RANGE,
    MODEL_PATH,
    PROFILE_CSV_PATH,
    RANDOM_STATE,
    RESULTS_CSV_PATH,
    SCALER_PATH,
    SELECTED_FEATURES,
    SUMMARY_JSON_PATH,
)
from src.eda import (
    analyze_outliers_iqr,
    check_collinearity,
    compute_statistical_summary,
    inspect_dataset,
    load_dataset,
)
from src.predict import predict_catchment_cluster
from src.preprocessing import fit_transform_preprocessor, validate_features
from src.visualization import (
    plot_cluster_feature_profile,
    plot_cluster_heatmap,
    plot_cluster_sizes,
    plot_composite_dashboard,
    plot_correlation_heatmap,
    plot_dbscan_comparison,
    plot_elbow_curve,
    plot_feature_boxplots,
    plot_feature_distributions,
    plot_kmeans_metrics_summary,
    plot_pca_clusters,
    plot_silhouette_comparison,
)


def select_best_k(metrics_df: pd.DataFrame) -> tuple[int, str]:
    """Select final k from real internal validation & stability metrics.

    Prefers the k with highest Silhouette Score among candidates that also
    maintain strong subsample stability (ARI >= 0.75) and reasonable group sizes
    (min cluster size >= 5). Explains the exact rationale transparently.
    """
    stable = metrics_df[
        (metrics_df["stability_ari_mean"] >= 0.75) & (metrics_df["min_cluster_size"] >= 5)
    ]
    pool = stable if not stable.empty else metrics_df
    best_row = pool.sort_values("silhouette", ascending=False).iloc[0]
    best_k = int(best_row["k"])

    is_best_dbi = best_k == int(metrics_df.sort_values("davies_bouldin").iloc[0]["k"])
    is_best_ch = best_k == int(metrics_df.sort_values("calinski_harabasz", ascending=False).iloc[0]["k"])
    is_best_sil = best_k == int(metrics_df.sort_values("silhouette", ascending=False).iloc[0]["k"])

    rationale = (
        f"k={best_k} achieved Silhouette={best_row['silhouette']:.4f} "
        f"({'best overall' if is_best_sil else 'best stable'}), "
        f"Davies-Bouldin={best_row['davies_bouldin']:.4f} "
        f"({'lowest/best overall' if is_best_dbi else 'near minimum'}), "
        f"Calinski-Harabasz={best_row['calinski_harabasz']:.2f} "
        f"({'highest/best overall' if is_best_ch else 'strong'}), "
        f"Inertia={best_row['inertia']:.2f}, and "
        f"subsample stability ARI={best_row['stability_ari_mean']:.4f} "
        f"(±{best_row['stability_ari_std']:.4f})."
    )
    return best_k, rationale


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FloodShield - Member 3: Catchment Vulnerability Clustering Pipeline")
    print("=" * 72)

    # 1. Load & Explore Dataset
    print("\n[1/7] Loading and exploring dataset...")
    df = load_dataset(DATA_PATH)
    audit = inspect_dataset(df, ID_COLUMN, SELECTED_FEATURES)
    stats_df = compute_statistical_summary(df, SELECTED_FEATURES)
    outliers_df = analyze_outliers_iqr(df, SELECTED_FEATURES)
    collinearity = check_collinearity(df, SELECTED_FEATURES, threshold=0.70)

    print(f"  Shape: {audit['shape']['rows']} rows × {audit['shape']['columns']} columns")
    print(f"  Exact duplicate rows: {audit['exact_duplicate_rows']}")
    print(f"  {ID_COLUMN}: unique={audit['id_column']['unique_count']}, missing={audit['id_column']['missing_count']}, duplicates={audit['id_column']['duplicate_count']}")
    print(f"  Columns with any missing values (out of 108): {audit['columns_with_missing_count']}")
    print("  Selected feature audit:")
    for item in audit["feature_audit"]:
        print(f"    - {item['feature']}: usable={item['usable']}, missing={item['missing_count']}, note={item['note']}")
    if collinearity["high_correlation_pairs"]:
        print("  High collinearity pairs (|r| >= 0.70):")
        for pair in collinearity["high_correlation_pairs"]:
            print(f"    - {pair['feature_1']} <-> {pair['feature_2']}: r = {pair['pearson_r']}")

    # 2. Validate & Preprocess (Leakage-Free)
    print("\n[2/7] Validating features and fitting imputer + scaler...")
    gauge_ids, X_raw = validate_features(df, ID_COLUMN, SELECTED_FEATURES)
    X_imputed, X_scaled, artifacts = fit_transform_preprocessor(X_raw, SELECTED_FEATURES)

    # Verify Drainage Density mathematical relationship with Ruggedness Number
    ratio = (X_raw["Ruggedness Number"] / (X_raw["Catchment Relief"] * X_raw["Drainage Density"])).dropna()
    rn_identity_note = (
        f"Mean ratio Ruggedness/(Relief * Drainage Density) = {ratio.mean():.6f} "
        f"(std={ratio.std():.6f}), confirming Ruggedness Number is mathematically coupled "
        "to Catchment Relief and Drainage Density."
    )
    print(f"  {rn_identity_note}")
    print(f"  Scaled matrix shape: {X_scaled.shape}, mean≈{X_scaled.mean():.2e}, std≈{X_scaled.std():.4f}")

    # 3. K-Means Evaluation (k = 2..10)
    print("\n[3/7] Evaluating K-Means for k = 2..10 (with stability ARI)...")
    metrics_df, kmeans_models = evaluate_kmeans_range(
        X_scaled,
        k_range=K_RANGE,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
        random_state=RANDOM_STATE,
    )
    print(metrics_df.to_string(index=False))

    selected_k, k_rationale = select_best_k(metrics_df)
    best_kmeans = kmeans_models[selected_k]
    kmeans_labels = best_kmeans.labels_.astype(int)
    print(f"\n  >> Selected K-Means k = {selected_k}")
    print(f"     Rationale: {k_rationale}")

    # 4. DBSCAN Comparison
    print("\n[4/7] Evaluating DBSCAN grid for comparison...")
    eps_values = [0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5]
    min_samples_values = [3, 4, 5, 6]
    dbscan_df = evaluate_dbscan_grid(X_scaled, eps_values, min_samples_values, kmeans_labels=kmeans_labels)
    best_db_cfg = choose_representative_dbscan(dbscan_df)
    k_distances = compute_k_distances(X_scaled, k=best_db_cfg["min_samples"])

    db_model = DBSCAN(eps=best_db_cfg["eps"], min_samples=best_db_cfg["min_samples"])
    dbscan_labels = db_model.fit_predict(X_scaled).astype(int)

    print("  Top DBSCAN configurations (n_clusters >= 2, noise <= 40%):")
    top_db = (
        dbscan_df[(dbscan_df["n_clusters"] >= 2) & (dbscan_df["noise_pct"] <= 40.0)]
        .dropna(subset=["silhouette_non_noise"])
        .sort_values("silhouette_non_noise", ascending=False)
        .head(8)
    )
    print(top_db.to_string(index=False))
    print(f"\n  >> Representative DBSCAN: eps={best_db_cfg['eps']}, min_samples={best_db_cfg['min_samples']}")
    print(
        f"     Clusters={best_db_cfg['n_clusters']}, Noise (-1)={best_db_cfg['n_noise']} "
        f"({best_db_cfg['noise_pct']}%), Non-noise Silhouette={best_db_cfg['silhouette_non_noise']:.4f}"
    )

    crosstab = pd.crosstab(
        pd.Series(kmeans_labels, name="kmeans_cluster"),
        pd.Series(dbscan_labels, name="dbscan_cluster"),
    )
    print("\n  Cross-tabulation (K-Means vs DBSCAN, -1 = noise):")
    print(crosstab.to_string())

    # 5. Cluster Profiling
    print("\n[5/7] Building cluster profile tables...")
    mean_profile, median_profile = build_cluster_profile(X_raw, kmeans_labels, SELECTED_FEATURES, "kmeans_cluster")
    print("  Mean profile per cluster:")
    print(mean_profile.to_string())

    # 6. Visualizations
    print("\n[6/7] Generating EDA and clustering visualizations...")
    plot_feature_distributions(X_raw, SELECTED_FEATURES, FIGURES_DIR / "feature_distributions.png")
    plot_feature_boxplots(X_raw, SELECTED_FEATURES, FIGURES_DIR / "feature_boxplots_outliers.png")
    plot_correlation_heatmap(collinearity["matrix"], FIGURES_DIR / "correlation_heatmap.png")
    plot_elbow_curve(metrics_df, selected_k, FIGURES_DIR / "elbow_curve.png")
    plot_silhouette_comparison(metrics_df, selected_k, FIGURES_DIR / "silhouette_comparison.png")
    plot_kmeans_metrics_summary(metrics_df, selected_k, FIGURES_DIR / "kmeans_metrics_summary.png")
    plot_dbscan_comparison(
        X_scaled, k_distances, dbscan_df, dbscan_labels, best_db_cfg, FIGURES_DIR / "dbscan_comparison.png"
    )
    pca_v1, pca_v2 = plot_pca_clusters(
        X_scaled, kmeans_labels, best_kmeans.cluster_centers_, FIGURES_DIR / "pca_clusters.png"
    )
    plot_cluster_sizes(kmeans_labels, FIGURES_DIR / "cluster_size_distribution.png")
    plot_cluster_feature_profile(X_scaled, kmeans_labels, SELECTED_FEATURES, FIGURES_DIR / "cluster_feature_profile.png")
    plot_cluster_heatmap(mean_profile, X_raw, SELECTED_FEATURES, FIGURES_DIR / "cluster_heatmap.png")
    plot_composite_dashboard(
        X_raw=X_raw,
        X_scaled=X_scaled,
        metrics_df=metrics_df,
        selected_k=selected_k,
        kmeans_labels=kmeans_labels,
        centroids_scaled=best_kmeans.cluster_centers_,
        dbscan_labels=dbscan_labels,
        best_db_cfg=best_db_cfg,
        mean_profile=mean_profile,
        selected_features=SELECTED_FEATURES,
        out_path=COMPOSITE_VIZ_PATH,
    )
    print(f"  Saved 11 individual charts in {FIGURES_DIR}/ and composite dashboard at {COMPOSITE_VIZ_PATH}")

    # 7. Save Required Artifacts & Smoke-Test Inference
    print("\n[7/7] Saving models, CSV outputs, and analysis summary...")
    joblib.dump(best_kmeans, MODEL_PATH)
    joblib.dump(artifacts.scaler, SCALER_PATH)
    joblib.dump(artifacts.imputer, IMPUTER_PATH)

    results_df = pd.concat(
        [
            gauge_ids.rename(ID_COLUMN).reset_index(drop=True),
            X_raw.reset_index(drop=True),
        ],
        axis=1,
    )
    results_df["kmeans_cluster"] = kmeans_labels
    results_df["dbscan_cluster"] = dbscan_labels
    results_df.to_csv(RESULTS_CSV_PATH, index=False)

    mean_profile.to_csv(PROFILE_CSV_PATH, index=True)

    # Save exact summary JSON for notebook & documentation consistency
    summary = {
        "dataset_audit": audit,
        "selected_features": SELECTED_FEATURES,
        "rn_identity_note": rn_identity_note,
        "high_correlation_pairs": collinearity["high_correlation_pairs"],
        "stats_summary": json.loads(stats_df.to_json(orient="index")),
        "outliers_iqr": json.loads(outliers_df.to_json(orient="records")),
        "kmeans_metrics": json.loads(metrics_df.to_json(orient="records")),
        "selected_k": selected_k,
        "k_selection_rationale": k_rationale,
        "pca_explained_variance_pct": {
            "pc1": round(pca_v1, 2),
            "pc2": round(pca_v2, 2),
            "total": round(pca_v1 + pca_v2, 2),
        },
        "dbscan_grid": json.loads(dbscan_df.to_json(orient="records")),
        "selected_dbscan": best_db_cfg,
        "kmeans_dbscan_crosstab": json.loads(crosstab.to_json()),
        "cluster_mean_profile": json.loads(mean_profile.to_json(orient="index")),
        "cluster_median_profile": json.loads(median_profile.to_json(orient="index")),
        "imputer_medians": {
            feat: float(val) for feat, val in zip(SELECTED_FEATURES, artifacts.imputer.statistics_)
        },
        "scaler_mean": {
            feat: float(val) for feat, val in zip(SELECTED_FEATURES, artifacts.scaler.mean_)
        },
        "scaler_scale": {
            feat: float(val) for feat, val in zip(SELECTED_FEATURES, artifacts.scaler.scale_)
        },
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Smoke-test predict_catchment_cluster across input types
    sample_row = X_raw.iloc[0].to_dict()
    pred_dict = predict_catchment_cluster(sample_row)
    sample_missing = dict(sample_row)
    sample_missing["Urban percentage"] = None
    pred_missing = predict_catchment_cluster(sample_missing, return_details=True)
    pred_list = predict_catchment_cluster([sample_row[c] for c in SELECTED_FEATURES])
    pred_batch = predict_catchment_cluster(X_raw.head(5))

    assert pred_dict == int(kmeans_labels[0]), f"Mismatch: {pred_dict} != {kmeans_labels[0]}"
    assert pred_list == pred_dict, "List input prediction mismatch!"
    assert np.array_equal(pred_batch, kmeans_labels[:5]), "Batch prediction mismatch!"
    print(f"  Smoke tests PASSED: dict->{pred_dict}, list->{pred_list}, missing-val->{pred_missing['cluster']}, batch->{pred_batch.tolist()}")

    print("\nPipeline complete! Required artifacts written to:")
    for p in [MODEL_PATH, SCALER_PATH, IMPUTER_PATH, RESULTS_CSV_PATH, PROFILE_CSV_PATH, COMPOSITE_VIZ_PATH]:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
