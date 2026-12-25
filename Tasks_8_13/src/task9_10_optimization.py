
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# Configuration
RANDOM_STATE = 42
POPULATION_SIZE = 6
ITERATIONS = 6

INERTIA = 0.7
COGNITIVE = 1.5
SOCIAL = 1.5


# Project paths
PART3_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PART3_DIR.parent

DATA_DIR = PROJECT_DIR / "Tasks_6_7" / "datasets"
RESULTS_DIR = PART3_DIR / "results"
MODELS_DIR = PART3_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# Hyperparameter search space
SEARCH_SPACE = {
    "n_estimators": [50, 75, 100, 125, 150, 175, 200],
    "max_depth": [None, 5, 10, 15, 20, 25, 30],
    "min_samples_split": [2, 3, 4, 6, 8, 10],
    "min_samples_leaf": [1, 2, 3, 4, 5],
    "max_features": ["sqrt", "log2", 0.5, 1.0]
}

PARAMETER_NAMES = list(SEARCH_SPACE.keys())

LOWER_BOUNDS = np.zeros(len(PARAMETER_NAMES))

UPPER_BOUNDS = np.array([
    len(SEARCH_SPACE[name]) - 1
    for name in PARAMETER_NAMES
], dtype=float)


# Random Forest settings from Task 8
BASELINE_POSITION = np.array(
    [2, 0, 0, 0, 0], dtype=float
)


def decode_position(position):
    """Convert particle coordinates to valid hyperparameters."""

    indices = np.rint(position).astype(int)

    indices = np.clip(
        indices,
        LOWER_BOUNDS.astype(int),
        UPPER_BOUNDS.astype(int)
    )

    return {
        name: SEARCH_SPACE[name][index]
        for name, index in zip(PARAMETER_NAMES, indices)
    }


def build_classifier(params):

    return RandomForestClassifier(
        **params,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def load_data(emerging=False):

    prefix = "emerging_" if emerging else ""

    train = pd.read_csv(
        DATA_DIR / f"{prefix}train_selected.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / f"{prefix}validation_selected.csv"
    )

    X_train = train.drop(columns=["class"])
    y_train = train["class"]

    X_val = validation.drop(columns=["class"])
    y_val = validation["class"]

    if X_train.columns.tolist() != X_val.columns.tolist():
        raise ValueError("Feature columns do not match.")

    if emerging:
        if 4 in y_train.unique() or 4 in y_val.unique():
            raise ValueError(
                "Emerging class leaked into historical data."
            )

    return X_train, y_train, X_val, y_val


class RFObjective:
    """Task 10: Minimize 1 - validation Macro-F1."""

    def __init__(self, X_train, y_train, X_val, y_val):

        self.X_train = X_train
        self.y_train = y_train

        self.X_val = X_val
        self.y_val = y_val

        self.labels = sorted(y_train.unique().tolist())

        self.records = []


    def __call__(self, position):

        params = decode_position(position)

        start_time = time.perf_counter()

        model = build_classifier(params)

        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_val)

        accuracy = accuracy_score(
            self.y_val,
            predictions
        )

        macro_f1 = f1_score(
            self.y_val,
            predictions,
            labels=self.labels,
            average="macro",
            zero_division=0
        )

        # Objective function
        objective_value = 1.0 - macro_f1

        elapsed_time = time.perf_counter() - start_time

        self.records.append({
            "Evaluation": len(self.records) + 1,
            **params,
            "Validation_Accuracy": accuracy,
            "Validation_Macro_F1": macro_f1,
            "Objective": objective_value,
            "Execution_Time_s": elapsed_time
        })

        return objective_value


def run_pso(
    objective,
    seed=RANDOM_STATE,
    population=POPULATION_SIZE,
    iterations=ITERATIONS,
    verbose=True
):

    rng = np.random.default_rng(seed)

    dimensions = len(PARAMETER_NAMES)

    # Initialize particle positions and velocities
    positions = rng.uniform(
        LOWER_BOUNDS,
        UPPER_BOUNDS,
        size=(population, dimensions)
    )

    # Include Task 8 baseline in the initial population
    positions[0] = BASELINE_POSITION.copy()

    velocities = np.zeros_like(positions)

    personal_best_positions = positions.copy()

    personal_best_scores = np.full(
        population,
        np.inf
    )

    global_best_position = None
    global_best_score = np.inf

    history = []

    for iteration in range(iterations):

        current_scores = []

        for i in range(population):

            score = objective(positions[i])

            current_scores.append(score)

            # Update personal best
            if score < personal_best_scores[i]:

                personal_best_scores[i] = score

                personal_best_positions[i] = (
                    positions[i].copy()
                )

            # Update global best
            if score < global_best_score:

                global_best_score = score

                global_best_position = positions[i].copy()

        history.append({
            "Iteration": iteration + 1,
            "Evaluations": (iteration + 1) * population,
            "Best_Objective": global_best_score,
            "Best_Validation_Macro_F1": (
                1.0 - global_best_score
            ),
            "Mean_Objective": float(
                np.mean(current_scores)
            )
        })

        if verbose:
            print(
                f"Iteration {iteration + 1}/{iterations}"
                f" | Best Macro-F1: "
                f"{1.0 - global_best_score:.6f}"
                f" | Objective: "
                f"{global_best_score:.6f}",
                flush=True
            )

        # Update particle velocities and positions
        if iteration < iterations - 1:

            r1 = rng.random((population, dimensions))
            r2 = rng.random((population, dimensions))

            velocities = (
                INERTIA * velocities
                + COGNITIVE * r1 * (
                    personal_best_positions - positions
                )
                + SOCIAL * r2 * (
                    global_best_position - positions
                )
            )

            velocity_limit = (
                UPPER_BOUNDS - LOWER_BOUNDS
            ) / 2.0

            velocities = np.clip(
                velocities,
                -velocity_limit,
                velocity_limit
            )

            positions = np.clip(
                positions + velocities,
                LOWER_BOUNDS,
                UPPER_BOUNDS
            )

    return (
        global_best_position,
        global_best_score,
        pd.DataFrame(history)
    )


def optimize_experiment(emerging=False):

    experiment = "emerging" if emerging else "standard"

    print("\n" + "=" * 65)
    print(f"PSO OPTIMIZATION: {experiment.upper()}")
    print("=" * 65)

    X_train, y_train, X_val, y_val = load_data(emerging)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Classes:", sorted(y_train.unique().tolist()))

    print(
        "Number of evaluations:",
        POPULATION_SIZE * ITERATIONS
    )

    objective = RFObjective(
        X_train,
        y_train,
        X_val,
        y_val
    )

    start_time = time.perf_counter()

    best_position, best_score, history = run_pso(
        objective
    )

    optimization_time = time.perf_counter() - start_time

    best_params = decode_position(best_position)

    evaluations = pd.DataFrame(objective.records)

    # Baseline is the first evaluated particle
    baseline_f1 = float(
        evaluations.iloc[0]["Validation_Macro_F1"]
    )

    baseline_accuracy = float(
        evaluations.iloc[0]["Validation_Accuracy"]
    )

    # Train selected optimized classifier
    best_model = build_classifier(best_params)

    best_model.fit(X_train, y_train)

    predictions = best_model.predict(X_val)

    best_accuracy = accuracy_score(
        y_val,
        predictions
    )

    best_f1 = f1_score(
        y_val,
        predictions,
        labels=sorted(y_train.unique().tolist()),
        average="macro",
        zero_division=0
    )

    if not np.isclose(best_f1, 1.0 - best_score):
        raise RuntimeError(
            "Final model score differs from PSO result."
        )

    # Save experiment results
    evaluations.to_csv(
        RESULTS_DIR /
        f"task9_10_{experiment}_evaluations.csv",
        index=False
    )

    history.to_csv(
        RESULTS_DIR /
        f"task9_10_{experiment}_convergence.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODELS_DIR /
        f"task9_10_{experiment}_optimized.joblib"
    )

    summary = {
        "experiment": experiment,
        "classifier": "Random Forest",
        "optimization_algorithm": "PSO",
        "objective_function": "1 - Validation Macro-F1",
        "best_hyperparameters": best_params,
        "baseline_validation_accuracy": baseline_accuracy,
        "baseline_validation_macro_f1": baseline_f1,
        "optimized_validation_accuracy": float(best_accuracy),
        "optimized_validation_macro_f1": float(best_f1),
        "best_objective": float(best_score),
        "macro_f1_improvement": float(
            best_f1 - baseline_f1
        ),
        "optimization_time_seconds": optimization_time,
        "population_size": POPULATION_SIZE,
        "iterations": ITERATIONS,
        "total_evaluations": len(objective.records),
        "inertia": INERTIA,
        "cognitive_coefficient": COGNITIVE,
        "social_coefficient": SOCIAL,
        "random_state": RANDOM_STATE,
        "search_space": SEARCH_SPACE,
        "selected_features": X_train.columns.tolist(),
        "training_classes": sorted(y_train.unique().tolist())
    }

    with open(
        RESULTS_DIR /
        f"task9_10_{experiment}_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nBest hyperparameters:")

    for name, value in best_params.items():
        print(f"  {name}: {value}")

    print(f"\nBaseline Macro-F1: {baseline_f1:.6f}")
    print(f"Optimized Macro-F1: {best_f1:.6f}")
    print(f"Optimized Accuracy: {best_accuracy:.6f}")
    print(f"Best Objective: {best_score:.6f}")

    print(
        f"Macro-F1 Improvement: "
        f"{best_f1 - baseline_f1:.6f}"
    )

    print(
        f"Optimization Time: "
        f"{optimization_time:.2f} seconds"
    )

    print(f"\n{experiment.upper()} OPTIMIZATION COMPLETED")


def main():

    selection_path = (
        RESULTS_DIR / "task8_selection.json"
    )

    with open(
        selection_path,
        "r",
        encoding="utf-8"
    ) as file:

        selection = json.load(file)

    if selection["selected_model"] != "Random Forest":
        raise ValueError(
            "Task 8 did not select Random Forest."
        )

    
    optimize_experiment(emerging=False)

    
    optimize_experiment(emerging=True)


    


if __name__ == "__main__":
    main()
