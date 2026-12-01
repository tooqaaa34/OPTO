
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

model = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

model.fit(X_hist)

hist_distances, hist_indices = model.kneighbors(X_hist)

hist_nearest_distances = hist_distances[:, 1]
hist_nearest_labels = y_hist[hist_indices[:, 1]]

threshold = np.percentile(
    hist_nearest_distances, 97.5
)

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

historical_mismatch = (
    hist_nearest_labels[hist_mask] != y_hist[hist_mask]
)

new_mismatch = (
    new_nearest_labels[new_mask] != y_new[new_mask]
)

print("\nCONCEPT DRIFT VALIDATION")
print("=" * 50)
print("Selected percentile: 97.5")
print("Distance threshold:", round(threshold, 4))
print("Historical matched records:", hist_mask.sum())
print("New matched records:", new_mask.sum())
print(
    "Historical mismatch rate:",
    round(historical_mismatch.mean() * 100, 2), "%"
)
print(
    "New mismatch rate:",
    round(new_mismatch.mean() * 100, 2), "%"
)

class_results = []

for class_id in sorted(np.unique(y_new)):
    h_mask = (y_hist == class_id) & hist_mask
    n_mask = (y_new == class_id) & new_mask

    h_rate = (
        np.mean(hist_nearest_labels[h_mask] != y_hist[h_mask]) * 100
        if h_mask.sum() else np.nan
    )

    n_rate = (
        np.mean(new_nearest_labels[n_mask] != y_new[n_mask]) * 100
        if n_mask.sum() else np.nan
    )

    class_results.append({
        "Class": class_id,
        "Historical_Records": h_mask.sum(),
        "New_Records": n_mask.sum(),
        "Historical_Mismatch_Rate": h_rate,
        "New_Mismatch_Rate": n_rate
    })

class_df = pd.DataFrame(class_results)

print("\nMismatch Rates Within Each Gas Class")
print(class_df.to_string(index=False))

output_path = RESULTS_DIR / "concept_drift_class_validation.csv"
class_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
