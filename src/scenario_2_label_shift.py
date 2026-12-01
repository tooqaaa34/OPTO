
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

old_data = pd.read_csv(DATASET_DIR / "historical_data.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data.csv")

class_names = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

old_counts = old_data["class"].value_counts().sort_index()
new_counts = new_data["class"].value_counts().sort_index()

comparison = pd.DataFrame({
    "Class": [class_names[i] for i in range(1, 7)],
    "Historical_Count": [old_counts.get(i, 0) for i in range(1, 7)],
    "New_Count": [new_counts.get(i, 0) for i in range(1, 7)]
})

comparison["Historical_Percentage"] = (
    comparison["Historical_Count"] / len(old_data) * 100
)

comparison["New_Percentage"] = (
    comparison["New_Count"] / len(new_data) * 100
)

comparison["Percentage_Change"] = (
    comparison["New_Percentage"] -
    comparison["Historical_Percentage"]
)

contingency_table = np.array([
    [old_counts.get(i, 0) for i in range(1, 7)],
    [new_counts.get(i, 0) for i in range(1, 7)]
])

chi2, p_value, dof, expected = chi2_contingency(
    contingency_table
)

cramers_v = np.sqrt(
    chi2 / (contingency_table.sum() * min(
        contingency_table.shape[0] - 1,
        contingency_table.shape[1] - 1
    ))
)

comparison.to_csv(
    RESULTS_DIR / "scenario_2_label_shift_results.csv",
    index=False
)

print("=" * 50)
print("LABEL DISTRIBUTION SHIFT ANALYSIS")
print("=" * 50)

print("\nClass Distribution Comparison:")
print(comparison.round(3).to_string(index=False))

print("\nChi-Square Statistic:", chi2)
print("P-Value:", p_value)
print("Degrees of Freedom:", dof)
print("Cramer's V:", cramers_v)

if p_value < 0.05:
    print("\nResult: Significant Label Distribution Shift detected.")
else:
    print("\nResult: No significant Label Distribution Shift detected.")

print("\nResults saved successfully.")
