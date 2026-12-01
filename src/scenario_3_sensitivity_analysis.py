
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

historical = pd.concat([
    pd.read_csv(DATASET_DIR / "train_scaled.csv"),
    pd.read_csv(DATASET_DIR / "validation_scaled.csv"),
    pd.read_csv(DATASET_DIR / "test_scaled.csv")
], ignore_index=True)

new_data = pd.read_csv(DATASET_DIR / "new_data_scaled.csv")

feature_cols = [c for c in historical.columns if c != "class"]

X_hist = historical[feature_cols].to_numpy()
y_hist = historical["class"].to_numpy()

X_new = new_data[feature_cols].to_numpy()
y_new = new_data["class"].to_numpy()

historical_nn = NearestNeighbors(n_neighbors=2)
historical_nn.fit(X_hist)

historical_distances, _ = historical_nn.kneighbors(X_hist)
historical_nearest_distances = historical_distances[:, 1]

new_nn = NearestNeighbors(n_neighbors=1)
new_nn.fit(X_hist)

new_distances, new_indices = new_nn.kneighbors(X_new)

new_distances = new_distances[:, 0]
new_indices = new_indices[:, 0]

nearest_historical_labels = y_hist[new_indices]

mismatch = y_new != nearest_historical_labels

percentiles = [90, 95, 97.5, 99]
results = []

for percentile in percentiles:
    threshold = np.percentile(
        historical_nearest_distances,
        percentile
    )

    matched = new_distances <= threshold

    matched_count = int(matched.sum())
    coverage = matched_count / len(new_data) * 100

    mismatch_rate = (
        mismatch[matched].mean() * 100
        if matched_count > 0 else np.nan
    )

    results.append({
        "Percentile": percentile,
        "Distance_Threshold": threshold,
        "Matched_Records": matched_count,
        "Coverage_Percent": coverage,
        "Mismatch_Rate_Percent": mismatch_rate
    })

results_df = pd.DataFrame(results)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULTS_DIR / "concept_drift_sensitivity.csv"
results_df.to_csv(output_path, index=False)

print("\nCONCEPT DRIFT SENSITIVITY ANALYSIS")
print("=" * 65)
print(results_df.to_string(index=False))
print("\nResults saved to:", output_path)
