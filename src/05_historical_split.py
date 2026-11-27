import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "datasets" / "historical_data.csv"

OUTPUT_DIR = PROJECT_DIR / "datasets"

df = pd.read_csv(DATASET_PATH)

X = df[[f"Feature{i}" for i in range(1, 129)]
].copy()

y = df["class"].copy()

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

train_data = X_train.copy()
train_data["class"] = y_train

validation_data = X_validation.copy()
validation_data["class"] = y_validation

test_data = X_test.copy()
test_data["class"] = y_test

train_data.to_csv(OUTPUT_DIR / "train_data.csv", index=False)
validation_data.to_csv(OUTPUT_DIR / "validation_data.csv", index=False)
test_data.to_csv(OUTPUT_DIR / "test_data.csv", index=False)

print("=" * 45)
print("HISTORICAL SPLIT COMPLETED")
print("=" * 45)

print("\nTraining Shape:", train_data.shape)
print("Validation Shape:", validation_data.shape)
print("Testing Shape:", test_data.shape)

print("\nTraining Class Distribution:")
print(train_data["class"].value_counts().sort_index())

print("\nValidation Class Distribution:")
print(validation_data["class"].value_counts().sort_index())

print("\nTesting Class Distribution:")
print(test_data["class"].value_counts().sort_index())

print("\nFiles saved successfully.")