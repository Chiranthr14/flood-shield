"""Reusable inference helper for Member 4 (Streamlit FloodShield app).

Loads the persisted preprocessing and K-Means artifacts:
- imputer.joblib
- scaler.joblib
- clustering_model.joblib

Exact expected feature order (8 features):
    0. "Drainage Area"
    1. "Catchment Relief"
    2. "Drainage Density"
    3. "Ruggedness Number"
    4. "Annual Precipitation"
    5. "Precipitation of Wettest Month"
    6. "Population Density"
    7. "Urban percentage"

Do NOT pass GaugeID as a numeric model feature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from .config import IMPUTER_PATH, MODEL_PATH, SCALER_PATH, SELECTED_FEATURES
except ImportError:  # Allow running this file directly as a standalone script
    from config import IMPUTER_PATH, MODEL_PATH, SCALER_PATH, SELECTED_FEATURES


def _normalize_input_to_dataframe(input_data: Any, feature_names: list[str]) -> pd.DataFrame:
    """Convert supported user inputs into an ordered pandas DataFrame."""
    if isinstance(input_data, pd.DataFrame):
        missing = [c for c in feature_names if c not in input_data.columns]
        if missing:
            raise KeyError(
                f"Input DataFrame is missing required feature(s): {missing}. "
                f"Expected columns: {feature_names}"
            )
        df = input_data[feature_names].copy()
    elif isinstance(input_data, pd.Series):
        missing = [c for c in feature_names if c not in input_data.index]
        if missing:
            raise KeyError(
                f"Input Series is missing required feature(s): {missing}. "
                f"Expected keys: {feature_names}"
            )
        df = pd.DataFrame([{c: input_data[c] for c in feature_names}])
    elif isinstance(input_data, Mapping):
        missing = [c for c in feature_names if c not in input_data]
        if missing:
            raise KeyError(
                f"Input dict is missing required feature(s): {missing}. "
                f"Expected keys: {feature_names}"
            )
        df = pd.DataFrame([{c: input_data[c] for c in feature_names}])
    elif isinstance(input_data, (Sequence, np.ndarray)) and not isinstance(input_data, (str, bytes)):
        arr = np.asarray(input_data, dtype=float)
        if arr.ndim == 1:
            if arr.shape[0] != len(feature_names):
                raise ValueError(
                    f"Expected {len(feature_names)} feature values in order {feature_names}, "
                    f"got {arr.shape[0]}."
                )
            arr = arr.reshape(1, -1)
        elif arr.ndim == 2:
            if arr.shape[1] != len(feature_names):
                raise ValueError(
                    f"Expected 2D array with {len(feature_names)} columns in order {feature_names}, "
                    f"got shape {arr.shape}."
                )
        else:
            raise ValueError(f"Input array must be 1D or 2D, got {arr.ndim}D.")
        df = pd.DataFrame(arr, columns=feature_names)
    else:
        raise TypeError(
            "Unsupported input_data type. Pass a dict, pandas Series, pandas DataFrame, "
            "list/tuple of 8 values, or numpy array of shape (8,) / (n, 8)."
        )

    # Convert to numeric (coercing invalid strings to NaN only if truly missing; fail on bad text)
    for col in feature_names:
        coerced = pd.to_numeric(df[col], errors="coerce")
        raw_non_null = df[col].notna()
        bad_mask = raw_non_null & coerced.isna()
        if bad_mask.any():
            bad_vals = df.loc[bad_mask, col].tolist()
            raise ValueError(f"Feature '{col}' contains non-numeric value(s): {bad_vals}")
        if np.isinf(coerced.dropna().to_numpy(dtype=float)).any():
            raise ValueError(f"Feature '{col}' contains infinite value(s).")
        df[col] = coerced.astype(float)

    return df


def load_artifacts(
    model_path: Path | str = MODEL_PATH,
    scaler_path: Path | str = SCALER_PATH,
    imputer_path: Path | str = IMPUTER_PATH,
) -> tuple[Any, Any, Any]:
    """Load saved K-Means model, StandardScaler, and SimpleImputer."""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    imputer = joblib.load(imputer_path)
    return model, scaler, imputer


def predict_catchment_cluster(
    input_data: Mapping[str, Any] | pd.Series | pd.DataFrame | Sequence[float] | np.ndarray,
    model_path: Path | str = MODEL_PATH,
    scaler_path: Path | str = SCALER_PATH,
    imputer_path: Path | str = IMPUTER_PATH,
    return_details: bool = False,
) -> int | np.ndarray | dict[str, Any]:
    """Predict the K-Means catchment cluster for one or more new catchments.

    Args:
        input_data: Catchment feature values as:
            - dict mapping exact feature names to values (single catchment),
            - pandas Series indexed by exact feature names (single catchment),
            - list/tuple/1D numpy array of 8 values in SELECTED_FEATURES order,
            - pandas DataFrame with exact feature columns (batch of catchments), or
            - 2D numpy array of shape (n_samples, 8) in SELECTED_FEATURES order.
            Missing values (None / np.nan) are imputed with the saved median imputer.
        model_path: Path to saved clustering_model.joblib.
        scaler_path: Path to saved scaler.joblib.
        imputer_path: Path to saved imputer.joblib.
        return_details: If True, return a dict containing cluster assignment(s),
            standardized feature values, and Euclidean distances to all centroids.

    Returns:
        - Single record & return_details=False -> int cluster label (e.g., 0, 1, ...)
        - Batch input  & return_details=False -> np.ndarray of int cluster labels
        - return_details=True -> dict with cluster, distances_to_centroids,
          imputed_values, and scaled_values.
    """
    is_single = (
        isinstance(input_data, (Mapping, pd.Series))
        or (isinstance(input_data, (Sequence, np.ndarray)) and not isinstance(input_data, (str, bytes))
            and np.asarray(input_data, dtype=object).ndim == 1)
    )

    df_input = _normalize_input_to_dataframe(input_data, SELECTED_FEATURES)
    model, scaler, imputer = load_artifacts(model_path, scaler_path, imputer_path)

    # Apply fitted preprocessing strictly in transform mode (no refitting)
    X_imputed = imputer.transform(df_input[SELECTED_FEATURES])
    X_scaled = scaler.transform(X_imputed)

    cluster_labels = model.predict(X_scaled).astype(int)
    distances = model.transform(X_scaled)  # Euclidean distances to each centroid

    if return_details:
        if is_single:
            return {
                "cluster": int(cluster_labels[0]),
                "distances_to_centroids": {
                    int(i): round(float(d), 4) for i, d in enumerate(distances[0])
                },
                "imputed_values": {
                    feat: float(val) for feat, val in zip(SELECTED_FEATURES, X_imputed[0])
                },
                "scaled_values": {
                    feat: round(float(val), 4) for feat, val in zip(SELECTED_FEATURES, X_scaled[0])
                },
                "note": (
                    "Cluster assignments reflect similarity in geographical, climatic, "
                    "and socioeconomic catchment features — not confirmed flood-risk labels."
                ),
            }
        return {
            "clusters": cluster_labels.tolist(),
            "distances_to_centroids": distances.round(4).tolist(),
            "imputed_values": X_imputed.tolist(),
            "scaled_values": X_scaled.round(4).tolist(),
            "note": (
                "Cluster assignments reflect similarity in geographical, climatic, "
                "and socioeconomic catchment features — not confirmed flood-risk labels."
            ),
        }

    return int(cluster_labels[0]) if is_single else cluster_labels


if __name__ == "__main__":
    # Quick smoke test using a realistic sample catchment dict (with one missing value)
    sample = {
        "Drainage Area": 4500.0,
        "Catchment Relief": 1000.0,
        "Drainage Density": 0.00016,
        "Ruggedness Number": 0.16,
        "Annual Precipitation": 1400.0,
        "Precipitation of Wettest Month": 350.0,
        "Population Density": 320.0,
        "Urban percentage": None,  # Tests median imputation gracefully
    }
    result = predict_catchment_cluster(sample, return_details=True)
    print("Sample prediction result:")
    print(result)
