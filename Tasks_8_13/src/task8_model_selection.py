
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# Reproducibility
RANDOM_STATE = 42

# Project paths
PART3_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PART3_DIR.parent

DATA_DIR = PROJECT_DIR / "Tasks_6_7" / "datasets"
RESULTS_DIR = PART3_DIR / "results"
MODELS_DIR = PART3_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_models():
    """Create candidate classification models."""

    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=3,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            random_state=RANDOM_STATE
        )
    }


def main():

    # Load historical training and validation datasets
    train = pd.read_csv(DATA_DIR / "train_selected.csv")
    validation = pd.read_csv(
        DATA_DIR / "validation_selected.csv"
    )

    # Separate selected features and target labels
    X_train = train.drop(columns=["class"])
    y_train = train["class"]

    X_val = validation.drop(columns=["class"])
    y_val = validation["class"]

    if X_train.columns.tolist() != X_val.columns.tolist():
        raise ValueError("Training and validation features differ.")

    labels = sorted(y_train.unique().tolist())

    if X_train.isna().any().any() or X_val.isna().any().any():
        raise ValueError("Missing values found in input features.")

    print("=" * 60)
    print("TASK 8: MODEL SELECTION")
    print("=" * 60)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Number of features:", X_train.shape[1])
    print("Classes:", labels)

    models = build_models()

    results = []
    class_results = []
    trained_models = {}

    # Train and evaluate each classifier
    for name, model in models.items():

        print(f"\nTraining {name}...", flush=True)

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        precision = precision_score(
            y_val,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro_Precision": precision,
            "Macro_Recall": recall,
            "Macro_F1": macro_f1,
            "Training_Time_s": training_time
        })

        # Save per-class evaluation metrics
        report = classification_report(
            y_val,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        for class_id in labels:

            metrics = report[str(class_id)]

            class_results.append({
                "Model": name,
                "Class": class_id,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1-score"],
                "Support": metrics["support"]
            })

        trained_models[name] = model

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Training time: {training_time:.2f} seconds")


    # Rank models by Macro-F1, then by accuracy
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["Macro_F1", "Accuracy"],
        ascending=[False, False]
    ).reset_index(drop=True)

    # Select the best model based on validation results
    best_row = results_df.iloc[0]
    best_name = best_row["Model"]
    best_model = trained_models[best_name]

    # Save comparison results
    results_df.to_csv(
        RESULTS_DIR / "task8_model_comparison.csv",
        index=False
    )

    pd.DataFrame(class_results).to_csv(
        RESULTS_DIR / "task8_per_class_metrics.csv",
        index=False
    )

    # Save the selected baseline classifier
    joblib.dump(
        best_model,
        MODELS_DIR / "task8_selected_baseline.joblib"
    )

    # Save model selection information for later tasks
    selection = {
        "selected_model": best_name,
        "validation_accuracy": float(best_row["Accuracy"]),
        "validation_macro_f1": float(best_row["Macro_F1"]),
        "selected_features": X_train.columns.tolist(),
        "random_state": RANDOM_STATE,
        "selection_criterion": "Macro-F1, then accuracy"
    }

    with open(
        RESULTS_DIR / "task8_selection.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(selection, file, indent=4)

    print("\n" + "=" * 60)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 60)

    print(results_df.round(4).to_string(index=False))

    print("\nSelected classifier:", best_name)
    print(f"Best Macro-F1: {best_row['Macro_F1']:.4f}")
    print(f"Best Accuracy: {best_row['Accuracy']:.4f}")

    print("\nResults saved to:", RESULTS_DIR)
    print("Selected model saved to:", MODELS_DIR)

   


if __name__ == "__main__":
    main()
