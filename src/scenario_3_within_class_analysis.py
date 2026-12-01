
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import ks_2samp
from statsmodels.stats.multitest import multipletests

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATASET_DIR / "train_data.csv")
validation = pd.read_csv(DATASET_DIR / "validation_data.csv")
test = pd.read_csv(DATASET_DIR / "test_data.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data.csv")

historical = pd.concat(
    [train, validation, test],
    ignore_index=True
)

feature_columns = [
    c for c in historical.columns if c.startswith("Feature")
]

class_ids = sorted(historical["class"].unique())

rows = []

for class_id in class_ids:
    old_class = historical.loc[
        historical["class"] == class_id, feature_columns
    ]

    new_class = new_data.loc[
        new_data["class"] == class_id, feature_columns
    ]

    for feature in feature_columns:
        old_values = old_class[feature].dropna()
        new_values = new_class[feature].dropna()

        if len(old_values) == 0 or len(new_values) == 0:
            continue

        statistic, p_value = ks_2samp(
            old_values,
            new_values
        )

        rows.append({
            "Class": class_id,
            "Feature": feature,
            "Historical_Count": len(old_values),
            "New_Count": len(new_values),
            "KS_Statistic": statistic,
            "P_Value": p_value
        })

results = pd.DataFrame(rows)

results["Adjusted_P_Value"] = np.nan
results["Significant"] = False

for class_id in class_ids:
    mask = results["Class"] == class_id

    reject, adjusted_p, _, _ = multipletests(
        results.loc[mask, "P_Value"],
        method="fdr_bh"
    )

    results.loc[mask, "Adjusted_P_Value"] = adjusted_p
    results.loc[mask, "Significant"] = reject

results.to_csv(
    RESULTS_DIR / "scenario_3_within_class_analysis.csv",
    index=False
)

print("\nWITHIN-CLASS FEATURE DISTRIBUTION ANALYSIS")
print("=" * 60)

for class_id in class_ids:
    subset = results[results["Class"] == class_id]

    significant_count = subset["Significant"].sum()

    print(
        f"\nClass {class_id}: "
        f"{significant_count}/{len(subset)} features changed significantly"
    )

    top_features = subset.sort_values(
        "KS_Statistic",
        ascending=False
    ).head(5)

    print(
        top_features[
            ["Feature", "KS_Statistic", "Adjusted_P_Value"]
        ].to_string(index=False)
    )

print("\nTotal comparisons:", len(results))
print(
    "Total significant comparisons:",
    int(results["Significant"].sum())
)

print("\nResults saved successfully.")
