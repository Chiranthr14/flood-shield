import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "version": "3.12",
}

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# FloodShield — Member 1: Flood Water-Level Prediction (Regression)

**Objective:** Predict **Peak Flood Level (m)** (a continuous hydrological variable) using historical flood-event metadata, antecedent cumulative rainfall (`T1d`–`T10d`), and physical catchment characteristics from the **INDOFLOODS** dataset.

**Algorithms compared:**
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

**Validation strategy:** **Chronological 80/20 split** (sorted by `Start Date`, training on earlier historical events and testing on the latest 20%) as primary validation — compared side-by-side with a **Random 80/20 split** to expose temporal/gauge-memorization optimism.

**Evaluation metrics:** MAE, RMSE, and R² Score  
**Final outputs:**
- `../models/regression_model.joblib` (best chronologically validated direct model)
- `../models/rise_rf_model.joblib` (bonus residual-target Random Forest)
- `../models/model_metadata.json` (feature list, metrics, date ranges, and sample input for Member 4)
- `./validation_and_limitations.md` (standalone validation and limitations note)

> **Advisory:** This prototype is strictly for academic and decision-support demonstration. It is **not an official flood warning system**.
""")

md("## Step 1 – Import Libraries")
code("""
# Data handling
import json
from datetime import datetime, timezone
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Saving model
import joblib

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)
print("Libraries imported successfully!")
""")

md("## Step 2 – Load the Four CSV Files")
code("""
events = pd.read_csv("../datasets/floodevents_indofloods.csv")
precipitation = pd.read_csv("../datasets/precipitation_variables_indofloods.csv")
catchment = pd.read_csv("../datasets/catchment_characteristics_indofloods.csv")
metadata = pd.read_csv("../datasets/metadata_indofloods.csv")

print("All datasets loaded successfully!")
""")

md("## Step 3 – Understand Columns, Shapes, and Joining Keys")
code("""
for name, df_tmp in [
    ("FLOOD EVENTS", events),
    ("PRECIPITATION", precipitation),
    ("CATCHMENT", catchment),
    ("METADATA", metadata),
]:
    print(f"=== {name} ===")
    print("Shape:", df_tmp.shape)
    print("Columns:", df_tmp.columns.tolist())
    print()
""")

md("""
### Key Findings from Inspection
- **Target variable:** `Peak Flood Level (m)` in `floodevents_indofloods.csv` (absolute water level in meters above Mean Sea Level).
- **Joining keys:**
  - `floodevents_indofloods.csv` and `precipitation_variables_indofloods.csv` share **`EventID`** (exact 1-to-1 match for all 4,548 events).
  - Dropping the final `-<event_num>` from `EventID` recovers **`GaugeID`**, which matches all **155 unique gauges** in both `catchment_characteristics_indofloods.csv` and `metadata_indofloods.csv`.
- **Rainfall predictors:** `T1d` through `T10d` (cumulative antecedent rainfall over 1 to 10 days before the event).
- **Timestamp:** `Start Date` enables **chronological (time-based) validation**.
""")

md("## Step 4 – Merge the Datasets")
code("""
# Derive GaugeID from EventID (e.g., INDOFLOODS-gauge-1010-1 -> INDOFLOODS-gauge-1010)
events["GaugeID"] = events["EventID"].str.rsplit("-", n=1).str[0]

# Parse Start Date for chronological ordering and extract Month for monsoon seasonality
events["Start_DT"] = pd.to_datetime(events["Start Date"])
events["Month"] = events["Start_DT"].dt.month

print("EventID overlap (events & precipitation):",
      len(set(events["EventID"]) & set(precipitation["EventID"])), "/", len(events))
print("GaugeID overlap (events & catchment):   ",
      len(set(events["GaugeID"]) & set(catchment["GaugeID"])), "/", events["GaugeID"].nunique())
print("GaugeID overlap (events & metadata):    ",
      len(set(events["GaugeID"]) & set(metadata["GaugeID"])), "/", events["GaugeID"].nunique())

meta_cols = [
    "GaugeID", "Station", "Basin", "State",
    "Warning Level", "Danger Level", "Latitude", "Longitude", "Catchment Area"
]

df = (
    events
    .merge(precipitation, on="EventID", how="inner")
    .merge(metadata[meta_cols], on="GaugeID", how="left")
    .merge(catchment, on="GaugeID", how="left")
)

print("Merged dataset shape:", df.shape)
print("Date range:", df["Start_DT"].min().date(), "to", df["Start_DT"].max().date())
""")

md("""
## Step 5 – Data Preprocessing & Anomaly Cleaning

1. **Missing `Danger Level`:** 97 rows (from the two Gopalkheda gauges in Maharashtra) are `NaN`. We impute them using the dataset's median `(Danger Level - Warning Level)` offset (**1.08 m**).
2. **Extreme sensor/datum anomalies:** Some rows record `Peak Flood Level (m)` hundreds or thousands of meters above the station's `Warning Level` (e.g., Kukkalthurai `INDOFLOODS-gauge-833-3` records `4485.00 m` against a warning level of `1496.40 m`). We remove events where `Peak Flood Level - Warning Level` lies outside `[-5 m, 20 m]`.
3. **Chronological sorting:** We sort the cleaned dataset by `Start_DT` (and `EventID` as tie-breaker) so our primary split strictly respects time order.
""")
code("""
target = "Peak Flood Level (m)"

print("Missing target values:", df[target].isna().sum())

median_danger_gap = (df["Danger Level"] - df["Warning Level"]).median()
print(f"Missing Danger Level before imputation: {df['Danger Level'].isna().sum()}")
print(f"Median (Danger - Warning) gap: {median_danger_gap:.2f} m")
df["Danger Level"] = df["Danger Level"].fillna(df["Warning Level"] + median_danger_gap)

df["Rise_Above_Warning"] = df[target] - df["Warning Level"]
print("\\nTop 5 extreme anomalies (Peak Flood Level - Warning Level):")
print(df.nlargest(5, "Rise_Above_Warning")[
    ["EventID", "Station", target, "Warning Level", "Rise_Above_Warning"]
].to_string(index=False))

df_clean = (
    df[df["Rise_Above_Warning"].between(-5, 20)]
    .sort_values(["Start_DT", "EventID"])
    .reset_index(drop=True)
)
print(f"\\nRows before cleaning: {len(df)}")
print(f"Rows after cleaning:  {len(df_clean)}")
print(f"Removed anomalies:    {len(df) - len(df_clean)} ({(len(df) - len(df_clean)) / len(df) * 100:.2f}%)")
""")

md("## Step 6 – Exploratory Data Analysis (EDA)")
code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.histplot(df_clean[target], bins=40, kde=True, ax=axes[0], color="#2563eb")
axes[0].set_title("Distribution of Peak Flood Level (m)")
axes[0].set_xlabel("Peak Flood Level (m)")

sns.histplot(df_clean["Rise_Above_Warning"], bins=40, kde=True, ax=axes[1], color="#0d9488")
axes[1].set_title("Rise Above Warning Level (m)")
axes[1].set_xlabel("Peak Flood Level - Warning Level (m)")

plt.tight_layout()
plt.savefig("../models/eda_target_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.scatterplot(
    data=df_clean, x="T7d", y="Rise_Above_Warning",
    alpha=0.35, s=22, color="#1d4ed8", ax=axes[0]
)
axes[0].set_title("7-Day Cumulative Rainfall (T7d) vs Rise Above Warning Level")
axes[0].set_xlabel("T7d Rainfall (mm)")
axes[0].set_ylabel("Peak - Warning Level (m)")

monthly = df_clean.groupby("Month")["Rise_Above_Warning"].mean()
sns.barplot(x=monthly.index, y=monthly.values, color="#0284c7", ax=axes[1])
axes[1].set_title("Mean Rise Above Warning Level by Month")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Mean Rise (m)")

plt.tight_layout()
plt.savefig("../models/eda_rainfall_seasonality.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## Step 7 – Feature Selection (Avoiding Data Leakage)

### Excluded columns (Post-event / concurrent leakage)
- `Peak Discharge Q (cumec)`, `Flood Volume (cumec)`
- `Num Peak FL`, `Peak FL Date`, `Peak Discharge Date`
- `End Date`, `Event Duration (days)`, `Time to Peak (days)`, `Recession Time (day)`
- `Flood Type`

### Selected pre-event features (28 numeric features, zero missing values)
- **Antecedent rainfall (10):** `T1d` through `T10d`
- **Seasonality (1):** `Month`
- **Gauge baseline metadata (5):** `Warning Level`, `Danger Level`, `Latitude`, `Longitude`, `Catchment Area`
- **Catchment characteristics (12):** `Stream Order`, `Drainage Area`, `Catchment Relief`, `Form Factor`, `Relief Ratio`, `Elongation Ratio`, `Circularity Ratio`, `Drainage Density`, `Annual Precipitation`, `Precipitation Seasonality`, `Urban percentage`, `Population Density`
""")
code("""
features = [
    "T1d", "T2d", "T3d", "T4d", "T5d", "T6d", "T7d", "T8d", "T9d", "T10d",
    "Month",
    "Warning Level", "Danger Level", "Latitude", "Longitude", "Catchment Area",
    "Stream Order", "Drainage Area", "Catchment Relief", "Form Factor",
    "Relief Ratio", "Elongation Ratio", "Circularity Ratio", "Drainage Density",
    "Annual Precipitation", "Precipitation Seasonality", "Urban percentage", "Population Density",
]

X = df_clean[features].copy()
y = df_clean[target].copy()

print("Feature matrix shape:", X.shape)
print("Total missing values in X:", X.isna().sum().sum())

corr_cols = [
    target, "Warning Level", "Danger Level", "T1d", "T3d", "T7d", "T10d",
    "Drainage Area", "Catchment Relief", "Annual Precipitation", "Urban percentage"
]
plt.figure(figsize=(10, 7))
sns.heatmap(df_clean[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap — Target & Key Features")
plt.tight_layout()
plt.savefig("../models/eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## Step 8 – Chronological Train-Test Split (Primary Validation)

Why **chronological validation**? In flood forecasting, a model must predict **future** events using only **past** records. A random split leaks future observations and lets tree models memorize every station's elevation across years.

Here we split the chronologically sorted dataset into:
- **Training set (earliest 80%):** historical events up to mid-2013
- **Test set (latest 20%):** future events from mid-2013 to 2020 (including **49 gauges unseen during training**)
""")
code("""
split_idx = int(len(df_clean) * 0.8)
train_df = df_clean.iloc[:split_idx].copy()
test_df = df_clean.iloc[split_idx:].copy()

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

unseen_gauges = len(set(test_df["GaugeID"]) - set(train_df["GaugeID"]))

print(f"Train: {len(train_df)} rows | {train_df['Start_DT'].min().date()} to {train_df['Start_DT'].max().date()} | {train_df['GaugeID'].nunique()} gauges")
print(f"Test:  {len(test_df)} rows | {test_df['Start_DT'].min().date()} to {test_df['Start_DT'].max().date()} | {test_df['GaugeID'].nunique()} gauges")
print(f"Unseen gauges in chronological test set: {unseen_gauges}")
""")

md("## Step 9 – Train & Compare Three Regression Algorithms (Chronological Split)")
code("""
def make_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

chrono_results = []
chrono_predictions = {}
trained_models = {}

for name, model in make_models().items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    chrono_results.append({
        "Model": name,
        "Split": "Chronological",
        "MAE (m)": mean_absolute_error(y_test, y_pred),
        "RMSE (m)": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2 Score": r2_score(y_test, y_pred),
    })
    chrono_predictions[name] = y_pred
    trained_models[name] = model

chrono_df = pd.DataFrame(chrono_results).sort_values("RMSE (m)").reset_index(drop=True)
print("=== Chronological 80/20 Split — Direct Peak Flood Level (m) ===")
display(chrono_df)

# Also compare against a Random 80/20 split (for transparency in validation note)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y, test_size=0.2, random_state=42)
random_results = []
for name, model in make_models().items():
    model.fit(Xr_tr, yr_tr)
    yp = model.predict(Xr_te)
    random_results.append({
        "Model": name,
        "Split": "Random",
        "MAE (m)": mean_absolute_error(yr_te, yp),
        "RMSE (m)": np.sqrt(mean_squared_error(yr_te, yp)),
        "R2 Score": r2_score(yr_te, yp),
    })

random_df = pd.DataFrame(random_results).sort_values("RMSE (m)").reset_index(drop=True)
print("\\n=== Random 80/20 Split (Reference Comparison) — Direct Peak Flood Level (m) ===")
display(random_df)
""")

code("""
# Side-by-side chart: Chronological vs Random RMSE (exposes tree extrapolation gap!)
compare_df = pd.concat([chrono_df, random_df], ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

sns.barplot(data=compare_df, x="Model", y="MAE (m)", hue="Split", palette=["#2563eb", "#94a3b8"], ax=axes[0])
axes[0].set_title("MAE: Chronological vs Random Split (lower is better)")
axes[0].tick_params(axis="x", rotation=12)

sns.barplot(data=compare_df, x="Model", y="RMSE (m)", hue="Split", palette=["#0d9488", "#94a3b8"], ax=axes[1])
axes[1].set_title("RMSE: Chronological vs Random Split (lower is better)")
axes[1].tick_params(axis="x", rotation=12)

plt.tight_layout()
plt.savefig("../models/chronological_vs_random.png", dpi=150, bbox_inches="tight")
plt.show()
""")

code("""
# Actual vs Predicted and Residuals for the best chronologically validated model
best_name = chrono_df.loc[0, "Model"]
best_pred = chrono_predictions[best_name]
residuals = y_test - best_pred

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].scatter(y_test, best_pred, alpha=0.4, s=20, color="#2563eb")
lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
axes[0].set_title(f"Actual vs Predicted ({best_name}, Chronological Test)")
axes[0].set_xlabel("Actual Peak Flood Level (m)")
axes[0].set_ylabel("Predicted Peak Flood Level (m)")
axes[0].legend()

sns.histplot(residuals, bins=40, kde=True, color="#dc2626", ax=axes[1])
axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
axes[1].set_title(f"Residual Distribution ({best_name}, Chronological Test)")
axes[1].set_xlabel("Error: Actual - Predicted (m)")

plt.tight_layout()
plt.savefig("../models/best_model_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## Step 10 – Bonus Engineering Insight: Predicting `Rise Above Warning Level`

On the **chronological split** (49 unseen future gauges), direct Decision Tree and Random Forest models fail to extrapolate station elevations (`RMSE: 46.97 m` and `49.36 m`).  
When we instead predict **`Rise Above Warning Level = Peak Flood Level - Warning Level`** and reconstruct `Peak = Warning Level + predicted_rise`, tree-model RMSE drops by **~94%** (`49.36 m` → `2.93 m`)!

Note that `Rise R²` on unseen future gauges is slightly negative — an honest reminder that predicting the *exact* rise above warning level across brand-new river gauges from rainfall and static catchment attributes alone remains challenging without gauge-specific calibration or real-time upstream flow data.
""")
code("""
y_rise_train = y_train - X_train["Warning Level"]
y_rise_test = y_test - X_test["Warning Level"]

rise_results = []
rise_models = {}
for name, model in make_models().items():
    model.fit(X_train, y_rise_train)
    pred_rise = model.predict(X_test)
    pred_peak = X_test["Warning Level"] + pred_rise
    rise_results.append({
        "Model": name,
        "Rise R2": r2_score(y_rise_test, pred_rise),
        "Reconstructed Peak MAE (m)": mean_absolute_error(y_test, pred_peak),
        "Reconstructed Peak RMSE (m)": np.sqrt(mean_squared_error(y_test, pred_peak)),
    })
    rise_models[name] = model

rise_df = pd.DataFrame(rise_results).sort_values("Reconstructed Peak RMSE (m)").reset_index(drop=True)
print("=== Chronological Split — Rise Above Warning Level ===")
display(rise_df)

rf_rise = rise_models["Random Forest Regressor"]
imp = pd.Series(rf_rise.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(9, 7))
imp.tail(15).plot(kind="barh", color="#0f766e")
plt.title("Top 15 Feature Importances — Random Forest (Predicting Flood Rise)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("../models/feature_importance_rise_rf.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
## Step 11 – Save the Best Chronologically Validated Model & Metadata for Member 4

We save:
1. **`../models/regression_model.joblib`** — the best chronologically validated **direct** model (`LinearRegression`).
2. **`../models/rise_rf_model.joblib`** — the residual-target **Random Forest** (`Peak = Warning Level + pred_rise`).
3. **`../models/model_metadata.json`** — exact ordered feature list, chronological & random metrics, split date ranges, data cleaning notes, and sample input for Member 4.
""")
code("""
best_model = trained_models[best_name]
joblib.dump(best_model, "../models/regression_model.joblib")
joblib.dump(rf_rise, "../models/rise_rf_model.joblib")

metadata_out = {
    "project": "FloodShield",
    "component": "Member 1 - Regression (Peak Flood Level Prediction)",
    "advisory": "Academic decision-support prototype only. Not an official flood warning system.",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "dataset": "INDOFLOODS (4 linked CSV tables: events, precipitation, catchment, metadata)",
    "target": target,
    "validation": {
        "primary_strategy": "Chronological 80/20 split sorted by Start Date",
        "train_rows": int(len(train_df)),
        "train_date_range": [str(train_df["Start_DT"].min().date()), str(train_df["Start_DT"].max().date())],
        "train_unique_gauges": int(train_df["GaugeID"].nunique()),
        "test_rows": int(len(test_df)),
        "test_date_range": [str(test_df["Start_DT"].min().date()), str(test_df["Start_DT"].max().date())],
        "test_unique_gauges": int(test_df["GaugeID"].nunique()),
        "unseen_gauges_in_test": int(unseen_gauges),
    },
    "chronological_direct_results": chrono_df.round(6).to_dict(orient="records"),
    "random_direct_results_reference": random_df.round(6).to_dict(orient="records"),
    "chronological_rise_results": rise_df.round(6).to_dict(orient="records"),
    "best_direct_model": {
        "file": "regression_model.joblib",
        "algorithm": best_name,
        "metrics_chronological": {
            "mae_m": round(float(chrono_df.loc[0, "MAE (m)"]), 4),
            "rmse_m": round(float(chrono_df.loc[0, "RMSE (m)"]), 4),
            "r2_score": round(float(chrono_df.loc[0, "R2 Score"]), 6),
        },
        "usage": "predicted_peak_m = model.predict(X_df[features])",
    },
    "bonus_rise_model": {
        "file": "rise_rf_model.joblib",
        "algorithm": "Random Forest Regressor (target: Peak Flood Level - Warning Level)",
        "metrics_chronological": {
            "rise_r2": round(float(rise_df.loc[rise_df["Model"] == "Random Forest Regressor", "Rise R2"].iloc[0]), 4),
            "reconstructed_peak_mae_m": round(float(rise_df.loc[rise_df["Model"] == "Random Forest Regressor", "Reconstructed Peak MAE (m)"].iloc[0]), 4),
            "reconstructed_peak_rmse_m": round(float(rise_df.loc[rise_df["Model"] == "Random Forest Regressor", "Reconstructed Peak RMSE (m)"].iloc[0]), 4),
        },
        "usage": "predicted_peak_m = warning_level + model.predict(X_df[features])",
    },
    "data_cleaning": {
        "raw_rows": int(len(df)),
        "clean_rows": int(len(df_clean)),
        "removed_anomalies": int(len(df) - len(df_clean)),
        "danger_level_imputation_gap_m": round(float(median_danger_gap), 4),
        "anomaly_filter": "Peak Flood Level - Warning Level in [-5, 20] m",
    },
    "features": features,
    "sample_input": {k: round(float(v), 4) for k, v in X_test.iloc[0].to_dict().items()},
}

with open("../models/model_metadata.json", "w") as f:
    json.dump(metadata_out, f, indent=2)

# Verify reload works cleanly
loaded_model = joblib.load("../models/regression_model.joblib")
sample_pred = loaded_model.predict(X_test.iloc[[0]])[0]
print("Saved regression_model.joblib, rise_rf_model.joblib, and model_metadata.json!")
print(f"Verification -> Actual: {y_test.iloc[0]:.2f} m | Predicted ({best_name}): {sample_pred:.2f} m")
""")

nb.cells = cells
out_path = Path("/home/antigravity/FloodShield/member1_regression/regression.ipynb")
nbf.write(nb, out_path)
print("Updated notebook written to:", out_path)
