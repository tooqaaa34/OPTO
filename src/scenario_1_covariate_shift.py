
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ks_2samp
from statsmodels.stats.multitest import multipletests

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

old_data = pd.read_csv(DATASET_DIR / "historical_data.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data.csv")

feature_columns = [f"Feature{i}" for i in range(1, 129)]

results = []

for feature in feature_columns:
    old_values = old_data[feature].values
    new_values = new_data[feature].values

    statistic, p_value = ks_2samp(old_values, new_values)

    results.append({
        "Feature": feature,
        "KS_Statistic": statistic,
        "P_Value": p_value
    })

results_df = pd.DataFrame(results)

rejected, adjusted_p, _, _ = multipletests(
    results_df["P_Value"],
    alpha=0.05,
    method="fdr_bh"
)

results_df["Adjusted_P_Value"] = adjusted_p
results_df["Significant"] = rejected

results_df = results_df.sort_values(
    "KS_Statistic",
    ascending=False
)

output_path = RESULTS_DIR / "scenario_1_covariate_shift_results.csv"
results_df.to_csv(output_path, index=False)

print("=" * 50)
print("COVARIATE SHIFT ANALYSIS")
print("=" * 50)

print("\nTotal Features:", len(feature_columns))
print("Significantly Changed Features:", rejected.sum())

print("\nTop 15 Changed Features:")
print(results_df.head(15).to_string(index=False))

print("\nResults saved to:", output_path)
