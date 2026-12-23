"""Inference wrapper for Member 2's frozen PRIMARY flood severity classifier.

Model: ExtraTreesClassifier (feature set: A1_geomorph_inc, 17 raw features)
Artifact: member2_classification/models/step2_5_v1/A1_geomorph_inc_extra_trees.joblib
Decision threshold: 0.50 (FIXED — do not tune on Test).

IMPORTANT:
- Preserves the frozen scikit-learn Pipeline (imputation + one-hot encoding +
  ExtraTreesClassifier) without retraining or modification.
- Returned `flood_score` and `severe_flood_score` are raw, UNCALIBRATED model
  scores from `predict_proba` (Test Brier = 0.2185), NOT strict calibrated
  probabilities or official flood warnings.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent
DEFAULT_MODEL_PATH = (
    PROJECT_DIR / "models" / "step2_5_v1" / "A1_geomorph_inc_extra_trees.joblib"
)
DEFAULT_LOOKUP_PATH = PROJECT_DIR / "data" / "catchment_lookup.csv"

EXPECTED_MODEL_SHA256 = (
    "8c7c8c2ada86f3092c26a53173f0b2957a141febbba09a60bfd5b320dadabdfa"
)
MODEL_ID = "primary_et_a1_geomorph_inc"
FIXED_THRESHOLD = 0.50
LABEL_MAP = {0: "Flood", 1: "Severe Flood"}

RAIN_FEATURES: List[str] = [f"d{i}" for i in range(1, 11)]
STATIC_CATCHMENT_FEATURES: List[str] = [
    "Stream Order",
    "Drainage Area",
    "Catchment Relief",
    "Drainage Density",
    "Soil type",
    "lithology type",
]
FEATURE_ORDER: List[str] = RAIN_FEATURES + ["Start Month"] + STATIC_CATCHMENT_FEATURES

KNOWN_SOIL_TYPES = {
    "Acrisols",
    "Cambisols",
    "Leptosols",
    "Lixisols",
    "Luvisols",
    "No dominant class",
    "Vertisols",
}
KNOWN_LITHOLOGY_TYPES = {
    "Acid plutonic rocks",
    "Basic volcanic rocks",
    "Metamorphics",
    "No dominant class",
    "Unconsolidated sediments",
}


def verify_model_checksum(
    model_path: Path = DEFAULT_MODEL_PATH,
    expected_sha256: str = EXPECTED_MODEL_SHA256,
) -> str:
    """Compute SHA-256 of the model file and verify exact match."""
    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"Primary model SHA-256 mismatch for {model_path}: "
            f"got {digest}, expected {expected_sha256}"
        )
    return digest


def load_model(
    model_path: Path = DEFAULT_MODEL_PATH, verify_checksum: bool = True
):
    """Load the frozen PRIMARY Extra Trees pipeline strictly read-only."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Primary model file not found: {path}")
    if verify_checksum:
        verify_model_checksum(path)
    return joblib.load(path)


def load_catchment_lookup(
    lookup_path: Path = DEFAULT_LOOKUP_PATH,
) -> pd.DataFrame:
    """Load the 155-row open-gauge static catchment lookup table."""
    path = Path(lookup_path)
    if not path.is_file():
        raise FileNotFoundError(f"Catchment lookup file not found: {path}")
    df = pd.read_csv(path)
    required = ["GaugeID"] + STATIC_CATCHMENT_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Catchment lookup missing required columns: {missing}")
    if df["GaugeID"].duplicated().any():
        raise ValueError("Catchment lookup contains duplicate GaugeID entries.")
    return df.set_index("GaugeID")


def cum_to_inc_rainfall(cumulative: Mapping[str, float]) -> Dict[str, float]:
    """Convert cumulative pre-onset T1d..T10d values into daily d1..d10 increments."""
    out = {"d1": float(cumulative["T1d"])}
    for i in range(2, 11):
        diff = float(cumulative[f"T{i}d"]) - float(cumulative[f"T{i - 1}d"])
        out[f"d{i}"] = max(diff, 0.0)
    return out


def _collect_row_warnings(row: pd.Series) -> List[str]:
    warnings: List[str] = []
    rain_vals = pd.to_numeric(row[RAIN_FEATURES], errors="coerce")
    if rain_vals.notna().any() and math.isclose(float(rain_vals.fillna(0.0).sum()), 0.0, abs_tol=1e-9):
        warnings.append(
            "All supplied antecedent rainfall values (d1-d10) sum to 0.0; "
            "verify rainfall feed is not truncated/missing (cf. INDOFLOODS 2020 cutoff)."
        )
    if rain_vals.isna().any():
        missing_r = [c for c in RAIN_FEATURES if pd.isna(row[c])]
        warnings.append(f"Missing rainfall values imputed with Train medians: {missing_r}")
    soil = row["Soil type"]
    if pd.notna(soil) and str(soil) not in KNOWN_SOIL_TYPES:
        warnings.append(
            f"Unseen 'Soil type' category '{soil}' encoded as all-zeros via handle_unknown='ignore'."
        )
    lith = row["lithology type"]
    if pd.notna(lith) and str(lith) not in KNOWN_LITHOLOGY_TYPES:
        warnings.append(
            f"Unseen 'lithology type' category '{lith}' encoded as all-zeros via handle_unknown='ignore'."
        )
    return warnings


def _to_feature_dataframe(
    events: Union[Mapping[str, object], Sequence[Mapping[str, object]], pd.DataFrame],
    lookup_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if isinstance(events, pd.DataFrame):
        df = events.copy()
    elif isinstance(events, Mapping):
        df = pd.DataFrame([dict(events)])
    elif isinstance(events, Sequence) and not isinstance(events, (str, bytes)):
        if len(events) == 0:
            raise ValueError("events sequence is empty.")
        df = pd.DataFrame([dict(r) for r in events])
    else:
        raise TypeError(
            "events must be a dict, a sequence of dicts, or a pandas DataFrame."
        )

    # Optionally enrich missing static catchment features using GaugeID lookup.
    if lookup_df is not None and "GaugeID" in df.columns:
        for col in STATIC_CATCHMENT_FEATURES:
            if col not in df.columns:
                df[col] = df["GaugeID"].map(lookup_df[col])
            else:
                df[col] = df[col].where(df[col].notna(), df["GaugeID"].map(lookup_df[col]))

    missing_cols = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required input feature columns: {missing_cols}. "
            f"Expected exact feature order: {FEATURE_ORDER}"
        )

    return df[FEATURE_ORDER].copy()


def predict_batch(
    events: Union[Sequence[Mapping[str, object]], pd.DataFrame],
    model=None,
    lookup_df: Optional[pd.DataFrame] = None,
    verify_checksum: bool = True,
) -> List[Dict[str, object]]:
    """Run batch inference and return structured uncalibrated model scores."""
    pipe = model if model is not None else load_model(verify_checksum=verify_checksum)
    X = _to_feature_dataframe(events, lookup_df=lookup_df)

    raw_probs = pipe.predict_proba(X)
    if list(pipe.named_steps["classifier"].classes_) != [0, 1]:
        raise ValueError(f"Unexpected classifier classes: {pipe.named_steps['classifier'].classes_}")

    outputs: List[Dict[str, object]] = []
    for idx in range(len(X)):
        flood_score = float(raw_probs[idx, 0])
        severe_score = float(raw_probs[idx, 1])
        pred_class = int(severe_score >= FIXED_THRESHOLD)
        outputs.append(
            {
                "model_id": MODEL_ID,
                "predicted_class": pred_class,
                "predicted_label": LABEL_MAP[pred_class],
                "flood_score": round(flood_score, 6),
                "severe_flood_score": round(severe_score, 6),
                "scores_calibrated": False,
                "threshold": FIXED_THRESHOLD,
                "warnings": _collect_row_warnings(X.iloc[idx]),
                "score_note": (
                    "Raw uncalibrated ExtraTreesClassifier model score (not a "
                    "calibrated probability or official CWC flood warning)."
                ),
            }
        )
    return outputs


def predict_single(
    event: Mapping[str, object],
    model=None,
    lookup_df: Optional[pd.DataFrame] = None,
    verify_checksum: bool = True,
) -> Dict[str, object]:
    """Run inference on a single event dictionary."""
    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping (dict) of feature values.")
    return predict_batch(
        [event],
        model=model,
        lookup_df=lookup_df,
        verify_checksum=verify_checksum,
    )[0]
