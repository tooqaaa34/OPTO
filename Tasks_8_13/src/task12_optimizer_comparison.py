
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

PROJECT_DIR = Path(__file__).resolve().parents[2]
PART_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "Tasks_6_7" / "datasets"
RESULTS_DIR = PART_DIR / "results"
MODELS_DIR = PART_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_EPOCHS = 200
GD_LEARNING_RATE = 0.5
SGD_LEARNING_RATE = 0.03
REGULARIZATION = 0.001
NEWTON_DAMPING = 0.0001
PATIENCE = 20
TOLERANCE = 1e-7


def load_data(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    if "class" not in data.columns:
        raise ValueError(f"Missing target column in {filename}")

    return data


train = load_data("train_selected.csv")
validation = load_data("validation_selected.csv")
test = load_data("test_selected.csv")

feature_columns = [
    column for column in train.columns
    if column != "class"
]

if not feature_columns:
    raise ValueError("No selected features found.")

if not (
    train.columns.tolist()
    == validation.columns.tolist()
    == test.columns.tolist()
):
    raise ValueError("Dataset columns do not match.")

if train.isnull().any().any():
    raise ValueError("Training data contains missing values.")

if validation.isnull().any().any():
    raise ValueError("Validation data contains missing values.")

if test.isnull().any().any():
    raise ValueError("Test data contains missing values.")

X_train = train[feature_columns].to_numpy(dtype=float)
X_val = validation[feature_columns].to_numpy(dtype=float)
X_test = test[feature_columns].to_numpy(dtype=float)

y_train = train["class"].to_numpy()
y_val = validation["class"].to_numpy()
y_test = test["class"].to_numpy()

classes = np.sort(np.unique(y_train))
n_classes = len(classes)

if n_classes < 2:
    raise ValueError("At least two classes are required.")

if not np.isin(y_val, classes).all():
    raise ValueError("Validation contains unknown classes.")

if not np.isin(y_test, classes).all():
    raise ValueError("Test contains unknown classes.")

if not all(
    np.isfinite(X).all()
    for X in (X_train, X_val, X_test)
):
    raise ValueError("Features contain non-finite values.")

X_train = np.column_stack(
    [X_train, np.ones(len(X_train))]
)

X_val = np.column_stack(
    [X_val, np.ones(len(X_val))]
)

X_test = np.column_stack(
    [X_test, np.ones(len(X_test))]
)

n_features = X_train.shape[1]

regularization_matrix = np.eye(n_features)
regularization_matrix[-1, -1] = 0

Y_train = np.column_stack([
    (y_train == class_id).astype(float)
    for class_id in classes
])


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def binary_loss(X, y, weights):
    probabilities = sigmoid(X @ weights)
    probabilities = np.clip(
        probabilities, 1e-12, 1 - 1e-12
    )

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    penalty = (
        REGULARIZATION
        * weights @ regularization_matrix @ weights
        / 2
    )

    return loss + penalty


def validation_loss(weights):
    losses = []

    for index in range(n_classes):
        losses.append(
            binary_loss(
                X_val,
                (y_val == classes[index]).astype(float),
                weights[index]
            )
        )

    return float(np.mean(losses))


def calculate_gradient(X, y, weights):
    probabilities = sigmoid(X @ weights)

    gradient = (
        X.T @ (probabilities - y)
    ) / len(X)

    gradient += (
        REGULARIZATION
        * regularization_matrix @ weights
    )

    return gradient


def calculate_hessian(X, weights):
    probabilities = sigmoid(X @ weights)

    diagonal_weights = (
        probabilities * (1 - probabilities)
    )

    hessian = (
        X.T @ (X * diagonal_weights[:, None])
    ) / len(X)

    hessian += (
        REGULARIZATION * regularization_matrix
    )

    return hessian


def predict(X, weights):
    probabilities = sigmoid(X @ weights.T)

    return classes[
        np.argmax(probabilities, axis=1)
    ]


def train_gd():
    weights = np.zeros(
        (n_classes, n_features)
    )

    best_weights = weights.copy()
    best_loss = float("inf")
    history = []
    patience_counter = 0

    start_time = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        probabilities = sigmoid(
            X_train @ weights.T
        )

        gradient = (
            (probabilities - Y_train).T @ X_train
        ) / len(X_train)

        gradient += (
            REGULARIZATION
            * weights @ regularization_matrix
        )

        weights -= GD_LEARNING_RATE * gradient

        current_loss = validation_loss(weights)
        history.append(current_loss)

        if current_loss < best_loss - TOLERANCE:
            best_loss = current_loss
            best_weights = weights.copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    elapsed = time.perf_counter() - start_time

    return best_weights, history, elapsed


def train_sgd():
    weights = np.zeros(
        (n_classes, n_features)
    )

    best_weights = weights.copy()
    best_loss = float("inf")
    history = []
    patience_counter = 0

    rng = np.random.default_rng(RANDOM_STATE)

    start_time = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        indices = rng.permutation(
            len(X_train)
        )

        learning_rate = (
            SGD_LEARNING_RATE
            / np.sqrt(1 + epoch * 0.1)
        )

        for index in indices:
            x = X_train[index]
            target = Y_train[index]

            probabilities = sigmoid(
                weights @ x
            )

            gradient = (
                (probabilities - target)[:, None]
                * x[None, :]
            )

            gradient += (
                REGULARIZATION
                * weights @ regularization_matrix
            )

            weights -= learning_rate * gradient

        current_loss = validation_loss(weights)
        history.append(current_loss)

        if current_loss < best_loss - TOLERANCE:
            best_loss = current_loss
            best_weights = weights.copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    elapsed = time.perf_counter() - start_time

    return best_weights, history, elapsed


def train_newton():
    weights = np.zeros(
        (n_classes, n_features)
    )

    best_weights = weights.copy()
    best_loss = float("inf")
    history = []
    patience_counter = 0

    start_time = time.perf_counter()

    for epoch in range(MAX_EPOCHS):

        for index in range(n_classes):
            target = Y_train[:, index]
            current_weights = weights[index].copy()

            training_loss = binary_loss(
                X_train,
                target,
                current_weights
            )

            gradient = calculate_gradient(
                X_train,
                target,
                current_weights
            )

            hessian = calculate_hessian(
                X_train,
                current_weights
            )

            damped_hessian = (
                hessian
                + NEWTON_DAMPING * np.eye(n_features)
            )

            direction = np.linalg.solve(
                damped_hessian,
                gradient
            )

            directional_derivative = (
                gradient @ direction
            )

            step_size = 1.0

            while step_size >= 1e-8:
                candidate = (
                    current_weights
                    - step_size * direction
                )

                candidate_loss = binary_loss(
                    X_train,
                    target,
                    candidate
                )

                if candidate_loss <= (
                    training_loss
                    - 1e-4
                    * step_size
                    * directional_derivative
                ):
                    weights[index] = candidate
                    break

                step_size *= 0.5

            if step_size < 1e-8:
                weights[index] = current_weights

        current_loss = validation_loss(weights)
        history.append(current_loss)

        if current_loss < best_loss - TOLERANCE:
            best_loss = current_loss
            best_weights = weights.copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    elapsed = time.perf_counter() - start_time

    return best_weights, history, elapsed


methods = {
    "Gradient Descent": train_gd,
    "Stochastic Gradient Descent": train_sgd,
    "Newton Method": train_newton
}

results = []
convergence = {}
models = {}

for method_name, training_function in methods.items():

    print("\n" + "=" * 60)
    print(method_name)
    print("=" * 60)

    weights, history, elapsed = training_function()

    predictions = predict(X_test, weights)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Optimizer": method_name,
        "Accuracy": accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1,
        "Best_Validation_Loss": min(history),
        "Epochs": len(history),
        "Execution_Time_Seconds": elapsed
    })

    convergence[method_name] = history
    models[method_name] = weights

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Best Validation Loss:", round(min(history), 6))
    print("Epochs:", len(history))
    print("Execution Time:", round(elapsed, 3), "seconds")

    print("\nPer-Class Results:")

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        zero_division=0,
        output_dict=True
    )

    for class_id in classes:
        class_result = report[str(class_id)]

        print(
            f"Class {class_id}: "
            f"Precision={class_result['precision']:.4f}, "
            f"Recall={class_result['recall']:.4f}, "
            f"F1={class_result['f1-score']:.4f}, "
            f"Support={int(class_result['support'])}"
        )


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro_F1",
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    RESULTS_DIR / "task12_optimizer_comparison.csv",
    index=False
)

convergence_rows = []

for method_name, losses in convergence.items():
    for epoch, loss in enumerate(losses, start=1):
        convergence_rows.append({
            "Optimizer": method_name,
            "Epoch": epoch,
            "Validation_Loss": loss
        })

convergence_df = pd.DataFrame(
    convergence_rows
)

convergence_df.to_csv(
    RESULTS_DIR / "task12_convergence.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 6))

for method_name, losses in convergence.items():
    ax.plot(
        range(1, len(losses) + 1),
        losses,
        label=method_name
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Loss")
ax.set_title("Task 12 - Optimizer Convergence Comparison")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "task12_convergence.png",
    dpi=160
)

plt.close(fig)

joblib.dump(
    {
        "models": models,
        "classes": classes,
        "features": feature_columns,
        "optimizers": list(methods.keys()),
        "regularization": REGULARIZATION,
        "random_state": RANDOM_STATE
    },
    MODELS_DIR / "task12_optimizer_models.joblib"
)

best_result = results_df.iloc[0]

summary = {
    "task": 12,
    "classifier": "One-vs-Rest Logistic Regression",
    "optimizers": list(methods.keys()),
    "training_records": len(train),
    "validation_records": len(validation),
    "test_records": len(test),
    "selected_features": len(feature_columns),
    "classes": classes.tolist(),
    "regularization": REGULARIZATION,
    "random_state": RANDOM_STATE,
    "max_epochs": MAX_EPOCHS,
    "best_optimizer": best_result["Optimizer"],
    "best_macro_f1": float(best_result["Macro_F1"])
}

with open(
    RESULTS_DIR / "task12_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 60)
print("TASK 12 FINAL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest Optimizer:", summary["best_optimizer"])
print("Best Macro-F1:", round(summary["best_macro_f1"], 4))
