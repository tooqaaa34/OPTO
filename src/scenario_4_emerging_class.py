
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATASET_DIR / "train_data.csv")
validation = pd.read_csv(DATASET_DIR / "validation_data.csv")
test = pd.read_csv(DATASET_DIR / "test_data.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data.csv")

emerging_class_id = 4

emerging_train = train[
    train["class"] != emerging_class_id
].copy()

emerging_validation = validation.copy()
emerging_test = test.copy()
emerging_new = new_data.copy()

emerging_class_records = emerging_new[
    emerging_new["class"] == emerging_class_id
].copy()

emerging_train.to_csv(
    DATASET_DIR / "emerging_train_data.csv",
    index=False
)

emerging_validation.to_csv(
    DATASET_DIR / "emerging_validation_data.csv",
    index=False
)

emerging_test.to_csv(
    DATASET_DIR / "emerging_test_data.csv",
    index=False
)

emerging_new.to_csv(
    DATASET_DIR / "emerging_new_data.csv",
    index=False
)

emerging_class_records.to_csv(
    DATASET_DIR / "emerging_class_records.csv",
    index=False
)

summary = pd.DataFrame({
    "Dataset": [
        "Original Training",
        "Initial Training After Exclusion",
        "Historical Validation",
        "Historical Test",
        "New Data",
        "Emerging Class Records"
    ],
    "Records": [
        len(train),
        len(emerging_train),
        len(emerging_validation),
        len(emerging_test),
        len(emerging_new),
        len(emerging_class_records)
    ]
})

summary.to_csv(
    RESULTS_DIR / "scenario_4_emerging_class_summary.csv",
    index=False
)

print("\nEMERGING NEW CLASS SCENARIO")
print("=" * 55)

print("\nDataset Summary")
print(summary.to_string(index=False))

print("\nClasses in Initial Training:")
print(sorted(emerging_train["class"].unique()))

print("\nClasses in Historical Validation:")
print(sorted(emerging_validation["class"].unique()))

print("\nClasses in Historical Test:")
print(sorted(emerging_test["class"].unique()))

print("\nClasses in New Data:")
print(sorted(emerging_new["class"].unique()))

print("\nEmerging Class ID:", emerging_class_id)
print("Emerging Class Records:", len(emerging_class_records))

if emerging_class_id in emerging_train["class"].unique():
    raise ValueError("Emerging class was not excluded from initial training.")

if emerging_class_id not in emerging_new["class"].unique():
    raise ValueError("Emerging class is missing from new data.")

print("\nAll files saved successfully.")
