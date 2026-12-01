
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

feature_columns = [f"Feature{i}" for i in range(1, 129)]

train = pd.read_csv(DATASET_DIR / "train_scaled.csv")
validation = pd.read_csv(DATASET_DIR / "validation_scaled.csv")
test = pd.read_csv(DATASET_DIR / "test_scaled.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data_scaled.csv")

historical = pd.concat(
    [train, validation, test],
    ignore_index=True
)

X_old = historical[feature_columns].values
y_old = historical["class"].values

X_new = new_data[feature_columns].values
y_new = new_data["class"].values

old_model = NearestNeighbors(n_neighbors=2)
old_model.fit(X_old)

old_distances, old_indices = old_model.kneighbors(X_old)

old_nearest_distances = old_distances[:, 1]
old_nearest_indices = old_indices[:, 1]

old_mismatches = (
    y_old != y_old[old_nearest_indices]
)

distance_threshold = np.percentile(
    old_nearest_distances, 97.5
)

new_model = NearestNeighbors(n_neighbors=1)
new_model.fit(X_old)

new_distances, new_indices = new_model.kneighbors(X_new)

new_nearest_distances = new_distances[:, 0]
new_nearest_indices = new_indices[:, 0]

new_nearest_labels = y_old[new_nearest_indices]

matched_mask = (
    new_nearest_distances <= distance_threshold
)

new_mismatches = (
    y_new[matched_mask] != new_nearest_labels[matched_mask]
)

old_mismatch_rate = old_mismatches.mean() * 100

if matched_mask.sum() > 0:
    new_mismatch_rate = new_mismatches.mean() * 100
else:
    new_mismatch_rate = np.nan

results = pd.DataFrame({
    "New_Class": y_new,
    "Nearest_Historical_Class": new_nearest_labels,
    "Nearest_Distance": new_nearest_distances,
    "Matched": matched_mask,
    "Label_Mismatch": y_new != new_nearest_labels
})

results.to_csv(
    RESULTS_DIR / "scenario_3_concept_drift_matches.csv",
    index=False
)

class_names = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

print("=" * 55)
print("CONCEPT DRIFT ANALYSIS")
print("=" * 55)

print("\nHistorical Records:", len(X_old))
print("New Records:", len(X_new))

print("\nHistorical Baseline:")
print("Historical Mismatch Rate:", round(old_mismatch_rate, 2), "%")

print("\nNew-to-Historical Matching:")
print("Selected Percentile: 97.5")
print("Distance Threshold:", round(distance_threshold, 4))
print("Matched New Records:", int(matched_mask.sum()))
print("Matching Coverage:", round(matched_mask.mean() * 100, 2), "%")

print(
    "New Mismatch Rate:",
    round(new_mismatch_rate, 2),
    "%"
)

print("\nClass Comparison Among Matched Records:")

class_comparison = pd.crosstab(
    results.loc[matched_mask, "New_Class"].map(class_names),
    results.loc[matched_mask, "Nearest_Historical_Class"].map(class_names)
)

print(class_comparison)

print("\nResults saved to:")
print(RESULTS_DIR / "scenario_3_concept_drift_matches.csv")
