
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "datasets" / "gas_sensor_clean.csv"
OUTPUT_PATH = PROJECT_DIR / "datasets" / "gas_sensor_prepared.csv"

df = pd.read_csv(DATASET_PATH)

feature_columns = [f"Feature{i}" for i in range(1, 129)]

required_columns = feature_columns + ["class", "batch", "concentration"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[required_columns].copy()

df[feature_columns] = df[feature_columns].apply(
    pd.to_numeric, errors="raise"
)

df["class"] = pd.to_numeric(df["class"], errors="raise").astype(int)
df["batch"] = pd.to_numeric(df["batch"], errors="raise").astype(int)
df["concentration"] = pd.to_numeric(
    df["concentration"], errors="raise"
)

if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values")

if not df["class"].isin(range(1, 7)).all():
    raise ValueError("Unexpected class labels found")

if not df["batch"].isin(range(1, 11)).all():
    raise ValueError("Unexpected batch numbers found")

df.to_csv(OUTPUT_PATH, index=False)

print("=" * 45)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 45)

print("\nDataset Shape:", df.shape)
print("Number of Features:", len(feature_columns))
print("Number of Classes:", df["class"].nunique())
print("Missing Values:", df.isnull().sum().sum())

print("\nClass Distribution:")
print(df["class"].value_counts().sort_index())

print("\nBatch Distribution:")
print(df["batch"].value_counts().sort_index())

print("\nSaved to:", OUTPUT_PATH)
