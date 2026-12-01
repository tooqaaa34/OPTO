
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

historical = pd.concat([
    pd.read_csv(DATASET_DIR / "train_scaled.csv"),
    pd.read_csv(DATASET_DIR / "validation_scaled.csv"),
    pd.read_csv(DATASET_DIR / "test_scaled.csv")
], ignore_index=True)

new_data = pd.read_csv(DATASET_DIR / "new_data_scaled.csv")

feature_columns = [
    col for col in historical.columns
    if col.startswith("Feature")
]

X_historical = historical[feature_columns].values
y_historical = historical["class"].values

X_new = new_data[feature_columns].values
y_new = new_data["class"].values

historical_neighbors = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

historical_neighbors.fit(X_historical)

historical_distances_all, historical_indices = (
    historical_neighbors.kneighbors(X_historical)
)

historical_distances = historical_distances_all[:, 1]
historical_nearest_labels = y_historical[
    historical_indices[:, 1]
]

threshold = np.percentile(historical_distances, 97.5)

new_neighbors = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean"
)

new_neighbors.fit(X_historical)

new_distances, new_indices = new_neighbors.kneighbors(X_new)

new_distances = new_distances.flatten()
new_nearest_labels = y_historical[new_indices.flatten()]

historical_results = pd.DataFrame({
    "True_Class": y_historical,
    "Nearest_Class": historical_nearest_labels,
    "Distance": historical_distances,
    "Mismatch": y_historical != historical_nearest_labels,
    "Data_Period": "Historical"
})

new_results = pd.DataFrame({
    "True_Class": y_new,
    "Nearest_Class": new_nearest_labels,
    "Distance": new_distances,
    "Mismatch": y_new != new_nearest_labels,
    "Data_Period": "New"
})

bins = [0, threshold, 5, 10, np.inf]

labels = [
    "Close",
    "Moderate",
    "Far",
    "Very Far"
]

historical_results["Distance_Group"] = pd.cut(
    historical_results["Distance"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

new_results["Distance_Group"] = pd.cut(
    new_results["Distance"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

results = pd.concat(
    [historical_results, new_results],
    ignore_index=True
)

matched_historical = historical_results[
    historical_results["Distance"] <= threshold
]

matched_new = new_results[
    new_results["Distance"] <= threshold
]

print("\nCONCEPT DRIFT COMPARISON")
print("=" * 50)
print("Selected percentile: 97.5")
print("Distance threshold:", round(threshold, 4))

print("\nHistorical matched records:", len(matched_historical))
print("New matched records:", len(matched_new))

print(
    "Historical mismatch rate:",
    round(matched_historical["Mismatch"].mean() * 100, 2), "%"
)

print(
    "New mismatch rate:",
    round(matched_new["Mismatch"].mean() * 100, 2), "%"
)

summary = results.groupby(
    ["Data_Period", "Distance_Group"],
    observed=False
).agg(
    Records=("Distance", "count"),
    Average_Distance=("Distance", "mean"),
    Mismatch_Rate=("Mismatch", "mean")
).reset_index()

summary["Mismatch_Rate"] *= 100

print("\nDistance Group Analysis")
print(summary.to_string(index=False))

results.to_csv(
    RESULTS_DIR / "concept_drift_all_records.csv",
    index=False
)

summary.to_csv(
    RESULTS_DIR / "concept_drift_coverage_summary.csv",
    index=False
)

print("\nResults saved successfully.")
