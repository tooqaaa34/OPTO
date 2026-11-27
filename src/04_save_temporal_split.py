import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "datasets" / "gas_sensor_prepared.csv"
OUTPUT_DIR = PROJECT_DIR / "datasets"

df = pd.read_csv(DATASET_PATH)

historical = df[df["batch"].between(1, 6)].copy()
new_data = df[df["batch"].between(7, 10)].copy()

historical_path = OUTPUT_DIR / "historical_data.csv"
new_path = OUTPUT_DIR / "new_data.csv"

historical.to_csv(historical_path, index=False)
new_data.to_csv(new_path, index=False)

print("TEMPORAL SPLIT SAVED SUCCESSFULLY")
print("Historical Data:", historical.shape)
print("New Data:", new_data.shape)
print("Historical File:", historical_path)
print("New Data File:", new_path)