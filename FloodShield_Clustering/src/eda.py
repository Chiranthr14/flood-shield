"""Exploratory Data Analysis (EDA) module for FloodShield catchment clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the INDOFLOODS catchment characteristics CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Place catchment_characteristics_indofloods.csv inside data/."
        )
    return pd.read_csv(csv_path)


def inspect_dataset(df: pd.DataFrame, id_col: str, selected_features: list[str]) -> dict[str, Any]:
    """Perform full-dataset and selected-feature structural inspection.

    Covers shape, column presence, data types, missing values, duplicates,
    and statistical summaries.
    """
    n_rows, n_cols = df.shape
    dtype_counts = df.dtypes.astype(str).value_counts().to_dict()

    # Full-dataset missing value analysis
    missing_counts = df.isna().sum()
    missing_cols = missing_counts[missing_counts > 0].sort_values(ascending=False)
    missing_summary = [
        {"column": col, "missing_count": int(cnt), "missing_pct": round(float(cnt / n_rows * 100), 2)}
        for col, cnt in missing_cols.items()
    ]

    # Duplicate checks
    exact_duplicates = int(df.duplicated().sum())
    id_exists = id_col in df.columns
    id_missing = int(df[id_col].isna().sum()) if id_exists else None
    id_duplicates = int(df[id_col].duplicated().sum()) if id_exists else None
    id_unique = int(df[id_col].nunique(dropna=True)) if id_exists else 0

    # Verify each requested feature exists and is numeric / usable
    feature_audit = []
    for feat in selected_features:
        exists = feat in df.columns
        if not exists:
            feature_audit.append(
                {
                    "feature": feat,
                    "exists": False,
                    "dtype": None,
                    "non_null_count": 0,
                    "missing_count": n_rows,
                    "non_numeric_count": 0,
                    "unique_count": 0,
                    "zero_count": 0,
                    "negative_count": 0,
                    "usable": False,
                    "note": "Column missing from dataset",
                }
            )
            continue

        raw_series = df[feat]
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        raw_missing = int(raw_series.isna().sum())
        coerced_missing = int(numeric_series.isna().sum())
        non_numeric_count = coerced_missing - raw_missing
        valid = numeric_series.dropna()

        notes = []
        if non_numeric_count > 0:
            notes.append(f"{non_numeric_count} non-numeric entries coerced to NaN")
        if raw_missing > 0:
            notes.append(f"{raw_missing} missing values (handled by median imputer)")
        if valid.std() == 0:
            notes.append("Zero variance (constant column)")
        elif valid.std() < 1e-3:
            notes.append(
                f"Very small raw magnitude (std={valid.std():.2e}); likely m/m^2 units, "
                "requiring StandardScaler so it contributes fairly"
            )
        if abs(float(valid.skew())) > 1.5:
            notes.append(f"Strongly skewed (skewness={valid.skew():.2f})")

        feature_audit.append(
            {
                "feature": feat,
                "exists": True,
                "dtype": str(raw_series.dtype),
                "non_null_count": int(valid.shape[0]),
                "missing_count": raw_missing,
                "non_numeric_count": non_numeric_count,
                "unique_count": int(valid.nunique()),
                "zero_count": int((valid == 0).sum()),
                "negative_count": int((valid < 0).sum()),
                "usable": bool(valid.shape[0] > 0 and valid.std() > 0),
                "note": "; ".join(notes) if notes else "Clean numeric feature",
            }
        )

    return {
        "shape": {"rows": int(n_rows), "columns": int(n_cols)},
        "dtype_counts": {str(k): int(v) for k, v in dtype_counts.items()},
        "columns_with_missing_count": int(len(missing_summary)),
        "top_missing_columns": missing_summary[:15],
        "exact_duplicate_rows": exact_duplicates,
        "id_column": {
            "name": id_col,
            "exists": id_exists,
            "unique_count": id_unique,
            "missing_count": id_missing,
            "duplicate_count": id_duplicates,
        },
        "feature_audit": feature_audit,
    }


def compute_statistical_summary(df: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    """Compute descriptive statistics including skewness and kurtosis for selected features."""
    X = df[selected_features].apply(pd.to_numeric, errors="coerce")
    stats = X.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    stats["missing"] = X.isna().sum()
    stats["skewness"] = X.skew()
    stats["kurtosis"] = X.kurtosis()
    cols = ["count", "missing", "mean", "std", "min", "5%", "25%", "50%", "75%", "95%", "max", "skewness", "kurtosis"]
    return stats[cols]


def analyze_outliers_iqr(df: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    """Identify outliers using the standard 1.5 * IQR rule and |z| > 3 rule."""
    rows = []
    X = df[selected_features].apply(pd.to_numeric, errors="coerce")
    for col in selected_features:
        s = X[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_low = int((s < lower).sum())
        n_high = int((s > upper).sum())
        n_iqr = n_low + n_high

        z_scores = (s - s.mean()) / s.std() if s.std() > 0 else pd.Series(np.zeros(len(s)))
        n_z3 = int((z_scores.abs() > 3).sum())

        rows.append(
            {
                "feature": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "outliers_low": n_low,
                "outliers_high": n_high,
                "total_iqr_outliers": n_iqr,
                "pct_iqr_outliers": round(n_iqr / len(s) * 100, 2),
                "z_gt_3_count": n_z3,
            }
        )
    return pd.DataFrame(rows)


def check_collinearity(df: pd.DataFrame, selected_features: list[str], threshold: float = 0.85) -> dict[str, Any]:
    """Compute Pearson correlation matrix and flag strongly correlated feature pairs."""
    X = df[selected_features].apply(pd.to_numeric, errors="coerce")
    corr = X.corr(method="pearson")
    high_pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= threshold:
                high_pairs.append({"feature_1": cols[i], "feature_2": cols[j], "pearson_r": round(val, 4)})
    high_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
    return {
        "matrix": corr,
        "high_correlation_pairs": high_pairs,
    }
