
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATASET_DIR / "train_scaled.csv")
validation = pd.read_csv(DATASET_DIR / "validation_scaled.csv")
test = pd.read_csv(DATASET_DIR / "test_scaled.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data_scaled.csv")

historical = pd.concat(
    [train, validation, test],
    ignore_index=True
)

feature_columns = [
    c for c in train.columns if c.startswith("Feature")
]

X_hist = historical[feature_columns].values
y_hist = historical["class"].values

X_new = new_data[feature_columns].values
y_new = new_data["class"].values

historical_model = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

historical_model.fit(X_hist)

hist_distances, hist_indices = historical_model.kneighbors(X_hist)

hist_nearest_distances = hist_distances[:, 1]
hist_nearest_labels = y_hist[hist_indices[:, 1]]

threshold = np.percentile(hist_nearest_distances, 97.5)

new_model = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean"
)

new_model.fit(X_hist)

new_distances, new_indices = new_model.kneighbors(X_new)

new_distances = new_distances.flatten()
new_nearest_labels = y_hist[new_indices.flatten()]

hist_mask = hist_nearest_distances <= threshold
new_mask = new_distances <= threshold

class_ids = sorted(np.unique(y_hist))

rows = []

for class_id in class_ids:
    h_mask = (y_hist == class_id) & hist_mask
    n_mask = (y_new == class_id) & new_mask

    h_count = h_mask.sum()
    n_count = n_mask.sum()

    h_rate = (
        np.mean(hist_nearest_labels[h_mask] != y_hist[h_mask])
        if h_count > 0 else np.nan
    )

    n_rate = (
        np.mean(new_nearest_labels[n_mask] != y_new[n_mask])
        if n_count > 0 else np.nan
    )

    rows.append({
        "Class": class_id,
        "Historical_Count": h_count,
        "New_Count": n_count,
        "Historical_Mismatch_Rate": h_rate * 100,
        "New_Mismatch_Rate": n_rate * 100
    })

class_results = pd.DataFrame(rows)

if class_results[
    ["Historical_Mismatch_Rate", "New_Mismatch_Rate"]
].isna().any().any():
    raise ValueError(
        "At least one class has no matched records in one of the periods."
    )

weights = (
    class_results["Historical_Count"] /
    class_results["Historical_Count"].sum()
)

historical_standardized = np.sum(
    weights * class_results["Historical_Mismatch_Rate"]
)

new_standardized = np.sum(
    weights * class_results["New_Mismatch_Rate"]
)

class_results["Historical_Weight"] = weights

class_results.to_csv(
    RESULTS_DIR / "concept_drift_label_adjustment.csv",
    index=False
)

print("\nLABEL DISTRIBUTION ADJUSTMENT")
print("=" * 55)

print("Selected percentile: 97.5")
print("Distance threshold:", round(threshold, 4))

print("\nMatched Records")
print("Historical:", hist_mask.sum(), "/", len(y_hist))
print("New:", new_mask.sum(), "/", len(y_new))

print(
    "Historical coverage:",
    round(hist_mask.mean() * 100, 2), "%"
)

print(
    "New coverage:",
    round(new_mask.mean() * 100, 2), "%"
)

print("\nClass Comparison")
print(class_results.to_string(index=False))

print("\nStandardized Mismatch Rates")
print("Historical:", round(historical_standardized, 2), "%")
print("New:", round(new_standardized, 2), "%")

print(
    "\nDifference:",
    round(new_standardized - historical_standardized, 2),
    "percentage points"
)

print("\nResults saved successfully.")
