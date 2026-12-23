import os
import re
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

DATA = "data"
RESULTS = "results"
MODELS = "models"

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

print("\n1. LOADING DATASETS")

events = pd.read_csv(f"{DATA}/floodevents_indofloods.csv")
rain = pd.read_csv(f"{DATA}/precipitation_variables_indofloods.csv")
catch = pd.read_csv(f"{DATA}/catchment_characteristics_indofloods.csv")
meta = pd.read_csv(f"{DATA}/metadata_indofloods.csv")

print("Events:", events.shape)
print("Rainfall:", rain.shape)
print("Catchment:", catch.shape)
print("Metadata:", meta.shape)

print("\n2. MERGING DATA")

# Extract station ID from event identifier
events["GaugeID"] = events["EventID"].str.extract(
    r"^(INDOFLOODS-gauge-\d+)-"
)

df = events.merge(
    rain, on="EventID", how="left", validate="one_to_one"
)

df = df.merge(
    meta, on="GaugeID", how="left", validate="many_to_one"
)

df = df.merge(
    catch, on="GaugeID", how="left", validate="many_to_one"
)

print("Merged shape:", df.shape)
print("Missing target:", df["Flood Type"].isna().sum())
print("Duplicate events:", df["EventID"].duplicated().sum())

df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce")
df = df.dropna(subset=["Flood Type", "Start Date"]).copy()

df = df[df["Flood Type"].isin(["Flood", "Severe Flood"])].copy()

print("\n3. TARGET DISTRIBUTION")
print(df["Flood Type"].value_counts())

# Extract month, which is available at the beginning of an event
df["Start Month"] = df["Start Date"].dt.month

# Pre-event rainfall
rain_features = [f"T{i}d" for i in range(1, 11)]

# Known station threshold and location/context information
metadata_features = [
    "Warning Level", "Danger Level",
    "Latitude", "Longitude", "Basin", "State"
]

# Catchment characteristics
catch_features = [
    "Stream Order",
    "Drainage Area",
    "Catchment Relief",
    "Drainage Density",
    "Annual Precipitation",
    "Population Density",
    "Road Density",
    "Urban percentage",
    "Land cover",
    "Soil type",
    "lithology type",
    "KoppenGeiger Climate Type"
]

features = [
    c for c in rain_features + metadata_features + catch_features + ["Start Month"]
    if c in df.columns
]

# Explicitly exclude post-event information and identifiers
X = df[features].copy()
y = df["Flood Type"].copy()

print("\nSelected features:", features)

# Chronological holdout: earlier events train, later events test
df = df.sort_values("Start Date").reset_index(drop=True)
X = df[features].copy()
y = df["Flood Type"].copy()

split = int(len(df) * 0.80)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print("\n4. CHRONOLOGICAL SPLIT")
print("Training:", X_train.shape)
print("Testing:", X_test.shape)
print("Training period:", df["Start Date"].iloc[0], "to", df["Start Date"].iloc[split-1])
print("Testing period:", df["Start Date"].iloc[split], "to", df["Start Date"].iloc[-1])

numeric = X_train.select_dtypes(include=np.number).columns.tolist()
categorical = X_train.select_dtypes(exclude=np.number).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric),
    ("cat", categorical_pipe, categorical)
])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", max_depth=8, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

print("\n5. TRAINING MODELS")

results = []
best_f1 = -1
best_name = None
best_pipeline = None

for name, model in models.items():
    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="Severe Flood", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="Severe Flood", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="Severe Flood", zero_division=0
    )

    print("Accuracy:", round(acc, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Severe Flood F1:", round(f1, 4))

    print(classification_report(y_test, predictions, zero_division=0))

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_pipeline = pipeline
        best_predictions = predictions

print("\n6. MODEL COMPARISON")

comparison = pd.DataFrame(results).sort_values(
    "F1", ascending=False
)
comparison.to_csv(f"{RESULTS}/model_comparison.csv", index=False)
print(comparison.to_string(index=False))

print("\n7. BEST MODEL:", best_name)

joblib.dump(best_pipeline, f"{MODELS}/flood_classifier.pkl")

pd.DataFrame(
    confusion_matrix(
        y_test, best_predictions,
        labels=["Flood", "Severe Flood"]
    ),
    index=["Actual Flood", "Actual Severe Flood"],
    columns=["Predicted Flood", "Predicted Severe Flood"]
).to_csv(f"{RESULTS}/confusion_matrix.csv")

with open(f"{RESULTS}/model_info.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "severe_flood_f1": best_f1,
        "features": features,
        "target": "Flood Type",
        "positive_class": "Severe Flood"
    }, f, indent=4)

print("\n8. COMPLETE")
print("Saved model: models/flood_classifier.pkl")
print("Saved comparison: results/model_comparison.csv")
print("Saved confusion matrix: results/confusion_matrix.csv")
print("Saved model information: results/model_info.json")
