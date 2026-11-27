import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "datasets" / "gas_sensor_prepared.csv"

df = pd.read_csv(DATASET_PATH)

historical = df[df["batch"].between(1, 6)].copy()
new_data = df[df["batch"].between(7, 10)].copy()

class_names = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

historical_counts = historical["class"].value_counts().sort_index()
new_counts = new_data["class"].value_counts().sort_index()

historical_percentages = (
    historical["class"].value_counts(normalize=True).sort_index() * 100
)

new_percentages = (
    new_data["class"].value_counts(normalize=True).sort_index() * 100
)

print("=" * 55)
print("TEMPORAL SPLIT ANALYSIS")
print("=" * 55)

print("\nHistorical Candidate: Batches 1-6")
print("Shape:", historical.shape)
print("\nBatch Distribution:")
print(historical["batch"].value_counts().sort_index())

print("\nClass Distribution:")
for class_id in sorted(class_names):
    print(
        class_names[class_id],
        "| Count:", historical_counts.get(class_id, 0),
        "| Percentage:", round(historical_percentages.get(class_id, 0), 2), "%"
    )

print("\n" + "=" * 55)

print("\nNew Data Candidate: Batches 7-10")
print("Shape:", new_data.shape)
print("\nBatch Distribution:")
print(new_data["batch"].value_counts().sort_index())

print("\nClass Distribution:")
for class_id in sorted(class_names):
    print(
        class_names[class_id],
        "| Count:", new_counts.get(class_id, 0),
        "| Percentage:", round(new_percentages.get(class_id, 0), 2), "%"
    )

print("\n" + "=" * 55)
print("TOTAL RECORDS:", len(df))
print("HISTORICAL RECORDS:", len(historical))
print("NEW RECORDS:", len(new_data))
print("=" * 55)