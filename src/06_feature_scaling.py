
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

feature_columns = [f"Feature{i}" for i in range(1, 129)]

train = pd.read_csv(DATASET_DIR / "train_data.csv")
validation = pd.read_csv(DATASET_DIR / "validation_data.csv")
test = pd.read_csv(DATASET_DIR / "test_data.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data.csv")

scaler = StandardScaler()

train[feature_columns] = scaler.fit_transform(
    train[feature_columns]
)

validation[feature_columns] = scaler.transform(
    validation[feature_columns]
)

test[feature_columns] = scaler.transform(
    test[feature_columns]
)

new_data[feature_columns] = scaler.transform(
    new_data[feature_columns]
)

train.to_csv(DATASET_DIR / "train_scaled.csv", index=False)
validation.to_csv(DATASET_DIR / "validation_scaled.csv", index=False)
test.to_csv(DATASET_DIR / "test_scaled.csv", index=False)
new_data.to_csv(DATASET_DIR / "new_data_scaled.csv", index=False)

joblib.dump(scaler, MODEL_DIR / "standard_scaler.pkl")

print("=" * 45)
print("FEATURE SCALING COMPLETED")
print("=" * 45)

print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)
print("New Data:", new_data.shape)

print("\nTraining Feature Means:")
print(train[feature_columns].mean().mean())

print("\nTraining Feature Standard Deviations:")
print(train[feature_columns].std().mean())

print("\nScaler saved successfully.")
print("Scaled datasets saved successfully.")
