"""Data validation and leakage-free preprocessing for catchment clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class PreprocessorArtifacts:
    """Fitted preprocessing objects and ordered feature schema."""

    imputer: SimpleImputer
    scaler: StandardScaler
    feature_names: list[str]


def validate_features(df: pd.DataFrame, id_col: str, selected_features: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    """Validate identifier and selected feature columns and return clean numeric frame.

    Raises informative errors if required columns are missing or non-usable.
    """
    if id_col not in df.columns:
        raise KeyError(f"Required identifier column '{id_col}' not found in dataset.")

    missing_cols = [col for col in selected_features if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required clustering feature columns: {missing_cols}")

    gauge_ids = df[id_col].astype(str).str.strip()
    if gauge_ids.duplicated().any():
        dup_ids = gauge_ids[gauge_ids.duplicated()].tolist()
        raise ValueError(f"Duplicate GaugeID values detected: {dup_ids[:5]}")

    X_raw = df[selected_features].copy()
    for col in selected_features:
        coerced = pd.to_numeric(X_raw[col], errors="coerce")
        if coerced.isna().all():
            raise ValueError(f"Feature '{col}' contains no valid numeric values.")
        if np.isinf(coerced.dropna()).any():
            raise ValueError(f"Feature '{col}' contains infinite values.")
        if coerced.dropna().nunique() < 2:
            raise ValueError(f"Feature '{col}' has zero variance (constant value).")
        X_raw[col] = coerced

    return gauge_ids, X_raw


def fit_transform_preprocessor(
    X_train: pd.DataFrame,
    selected_features: list[str],
) -> tuple[np.ndarray, np.ndarray, PreprocessorArtifacts]:
    """Fit SimpleImputer (median) and StandardScaler strictly on training data.

    Returning both imputed unscaled and standardized arrays keeps downstream
    interpretation transparent while preventing preprocessing data leakage.
    """
    X_ordered = X_train[selected_features].apply(pd.to_numeric, errors="coerce")

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_ordered)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    artifacts = PreprocessorArtifacts(
        imputer=imputer,
        scaler=scaler,
        feature_names=list(selected_features),
    )
    return X_imputed, X_scaled, artifacts


def transform_new_data(
    X_new: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    selected_features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply already-fitted imputer and scaler to unseen catchment records (no refitting)."""
    missing_cols = [col for col in selected_features if col not in X_new.columns]
    if missing_cols:
        raise KeyError(f"Input data is missing required features: {missing_cols}")

    X_ordered = X_new[selected_features].apply(pd.to_numeric, errors="coerce")
    if np.isinf(X_ordered.to_numpy(dtype=float)).any():
        raise ValueError("Input data contains infinite values.")

    X_imputed = imputer.transform(X_ordered)
    X_scaled = scaler.transform(X_imputed)
    return X_imputed, X_scaled
