import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_DIR / "raw_data"
OUTPUT_DIR = PROJECT_DIR / "datasets"

OUTPUT_DIR.mkdir(exist_ok=True)

all_data = []


gas_names = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}


for batch_num in range(1, 11):

    filename = RAW_DATA_DIR / f"batch{batch_num}.dat"

    print(f"Reading {filename.name} ...")

    with open(filename, "r") as file:

        for line_number, line in enumerate(file, start=1):

            parts = line.strip().split()

            if not parts:
                continue

            
            label, concentration = parts[0].split(";")

            label = int(label)
            concentration = float(concentration)

            features = {}

            for item in parts[1:]:
                index, value = item.split(":")
                features[int(index)] = float(value)

           
            if len(features) != 128:
                raise ValueError(
                    f"Expected 128 features in {filename.name}, "
                    f"line {line_number}, found {len(features)}"
                )

            row = {
                "class": label,
                "gas_name": gas_names[label],
                "concentration": concentration,
                "batch": batch_num
            }

            for i in range(1, 129):
                row[f"Feature{i}"] = features[i]

            all_data.append(row)


df = pd.DataFrame(all_data)

output_path = OUTPUT_DIR / "gas_sensor_clean.csv"
df.to_csv(output_path, index=False)


print("\n" + "=" * 45)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 45)

print("Dataset Shape:", df.shape)

print("\nClass Distribution:")
print(df["gas_name"].value_counts())

print("\nBatch Distribution:")
print(df["batch"].value_counts().sort_index())

print("\nMissing Values:", df.isnull().sum().sum())

print("\nSaved to:", output_path)
