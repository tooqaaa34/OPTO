
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score

from task9_10_optimization import (
    load_data,
    build_classifier,
    RESULTS_DIR,
    MODELS_DIR
)


RANDOM_STATE = 123

POPULATION_SIZE = 12
ITERATIONS = 15

INERTIA = 0.7
COGNITIVE = 1.5
SOCIAL = 1.5


SEARCH_SPACE = {
    "n_estimators": [100, 200, 300, 400, 500],

    "max_depth": [None, 5, 10, 15, 20, 30, 40],

    "min_samples_split": [2, 3, 5, 10, 15],

    "min_samples_leaf": [1, 2, 3, 5, 8],

    "max_features": [
        "sqrt", "log2", 0.3, 0.5, 0.7, 1.0
    ],

    "criterion": [
        "gini", "entropy", "log_loss"
    ],

    "max_samples": [
        None, 0.6, 0.8, 0.9
    ],

    "class_weight": [
        None, "balanced", "balanced_subsample"
    ]
}


PARAMETER_NAMES = list(SEARCH_SPACE.keys())

LOWER_BOUNDS = np.zeros(len(PARAMETER_NAMES))

UPPER_BOUNDS = np.array([
    len(SEARCH_SPACE[name]) - 1
    for name in PARAMETER_NAMES
], dtype=float)


def decode_position(position):

    indices = np.rint(position).astype(int)

    indices = np.clip(
        indices,
        LOWER_BOUNDS.astype(int),
        UPPER_BOUNDS.astype(int)
    )

    return {
        name: SEARCH_SPACE[name][index]
        for name, index in zip(
            PARAMETER_NAMES,
            indices
        )
    }


def encode_parameters(params):

    return np.array([
        SEARCH_SPACE[name].index(params[name])
        for name in PARAMETER_NAMES
    ], dtype=float)


class AdvancedObjective:

    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val
    ):

        self.X_train = X_train
        self.y_train = y_train

        self.X_val = X_val
        self.y_val = y_val

        self.labels = sorted(
            y_train.unique().tolist()
        )

        self.records = []
        self.cache = {}


    def __call__(self, position):

        params = decode_position(position)

        key = tuple(
            params[name]
            for name in PARAMETER_NAMES
        )

        start = time.perf_counter()

        cached = key in self.cache

        if cached:

            accuracy, macro_f1 = self.cache[key]

        else:

            model = build_classifier(params)

            model.fit(
                self.X_train,
                self.y_train
            )

            predictions = model.predict(
                self.X_val
            )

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

            self.cache[key] = (
                accuracy,
                macro_f1
            )

        objective_value = 1.0 - macro_f1

        elapsed = time.perf_counter() - start

        self.records.append({
            "Evaluation": len(self.records) + 1,
            **params,
            "Validation_Accuracy": accuracy,
            "Validation_Macro_F1": macro_f1,
            "Objective": objective_value,
            "Execution_Time_s": elapsed,
            "Cached": cached
        })

        return objective_value


def run_advanced_pso(
    objective,
    initial_position
):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    dimensions = len(PARAMETER_NAMES)

    positions = rng.uniform(
        LOWER_BOUNDS,
        UPPER_BOUNDS,
        size=(POPULATION_SIZE, dimensions)
    )

    positions[0] = initial_position.copy()

    velocities = np.zeros_like(positions)

    personal_best_positions = positions.copy()

    personal_best_scores = np.full(
        POPULATION_SIZE,
        np.inf
    )

    global_best_position = None
    global_best_score = np.inf

    history = []

    for iteration in range(ITERATIONS):

        scores = []

        for i in range(POPULATION_SIZE):

            score = objective(positions[i])

            scores.append(score)

            if score < personal_best_scores[i]:

                personal_best_scores[i] = score

                personal_best_positions[i] = (
                    positions[i].copy()
                )

            if score < global_best_score:

                global_best_score = score

                global_best_position = (
                    positions[i].copy()
                )

        history.append({
            "Iteration": iteration + 1,

            "Evaluations": (
                (iteration + 1) * POPULATION_SIZE
            ),

            "Unique_Evaluations": len(
                objective.cache
            ),

            "Best_Objective": global_best_score,

            "Best_Validation_Macro_F1": (
                1.0 - global_best_score
            ),

            "Mean_Objective": float(
                np.mean(scores)
            )
        })

        print(
            f"Iteration {iteration + 1}/{ITERATIONS} | "
            f"Best Macro-F1: {1.0 - global_best_score:.6f} | "
            f"Best Objective: {global_best_score:.6f}"
        )

        r1 = rng.random(
            (POPULATION_SIZE, dimensions)
        )

        r2 = rng.random(
            (POPULATION_SIZE, dimensions)
        )

        velocities = (
            INERTIA * velocities
            + COGNITIVE * r1
            * (personal_best_positions - positions)
            + SOCIAL * r2
            * (global_best_position - positions)
        )

        velocities = np.clip(
            velocities,
            -UPPER_BOUNDS,
            UPPER_BOUNDS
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

    experiment = (
        "emerging" if emerging else "standard"
    )

    X_train, y_train, X_val, y_val = (
        load_data(emerging=emerging)
    )

    previous_path = (
        RESULTS_DIR /
        f"task9_10_extended_{experiment}_summary.json"
    )

    with open(
        previous_path,
        "r",
        encoding="utf-8"
    ) as file:

        previous_summary = json.load(file)

    previous_f1 = previous_summary[
        "extended_validation_macro_f1"
    ]

    previous_accuracy = previous_summary[
        "extended_validation_accuracy"
    ]

    previous_params = previous_summary[
        "best_hyperparameters"
    ].copy()

    previous_params.setdefault(
        "criterion", "gini"
    )

    previous_params.setdefault(
        "max_samples", None
    )

    previous_params.setdefault(
        "class_weight", None
    )

    initial_params = {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "criterion": "gini",
        "max_samples": None,
        "class_weight": None
    }

    if all(
        previous_params.get(name)
        in SEARCH_SPACE[name]
        for name in PARAMETER_NAMES
    ):

        initial_params = previous_params

    initial_position = encode_parameters(
        initial_params
    )

    objective = AdvancedObjective(
        X_train,
        y_train,
        X_val,
        y_val
    )

    start_time = time.perf_counter()

    print(f"\nExperiment: {experiment}")

    best_position, best_score, history = (
        run_advanced_pso(
            objective,
            initial_position
        )
    )

    optimization_time = (
        time.perf_counter() - start_time
    )

    best_params = decode_position(
        best_position
    )

    best_model = build_classifier(
        best_params
    )

    best_model.fit(
        X_train,
        y_train
    )

    predictions = best_model.predict(
        X_val
    )

    best_accuracy = accuracy_score(
        y_val,
        predictions
    )

    best_f1 = f1_score(
        y_val,
        predictions,
        labels=objective.labels,
        average="macro",
        zero_division=0
    )

    improvement = float(
        best_f1 - previous_f1
    )

    improved = improvement > 1e-12

    pd.DataFrame(objective.records).to_csv(
        RESULTS_DIR /
        f"task9_10_advanced_{experiment}_evaluations.csv",
        index=False
    )

    history.to_csv(
        RESULTS_DIR /
        f"task9_10_advanced_{experiment}_convergence.csv",
        index=False
    )

    model_name = (
        f"task9_10_advanced_{experiment}_optimized.joblib"
    )

    joblib.dump(
        best_model,
        MODELS_DIR / model_name
    )

    if improved:

        recommended_model = model_name

    else:

        recommended_model = previous_summary[
            "recommended_model"
        ]

    summary = {
        "experiment": experiment,

        "classifier": "Random Forest",

        "algorithm": "Advanced PSO",

        "objective_function": (
            "1 - Validation Macro-F1"
        ),

        "previous_validation_accuracy": (
            previous_accuracy
        ),

        "previous_validation_macro_f1": (
            previous_f1
        ),

        "advanced_validation_accuracy": float(
            best_accuracy
        ),

        "advanced_validation_macro_f1": float(
            best_f1
        ),

        "macro_f1_improvement": improvement,

        "improved": improved,

        "best_objective": float(best_score),

        "best_hyperparameters": best_params,

        "recommended_model": recommended_model,

        "population_size": POPULATION_SIZE,

        "iterations": ITERATIONS,

        "total_evaluations": len(
            objective.records
        ),

        "unique_evaluations": len(
            objective.cache
        ),

        "inertia": INERTIA,

        "cognitive_coefficient": COGNITIVE,

        "social_coefficient": SOCIAL,

        "pso_random_state": RANDOM_STATE,

        "classifier_random_state": 42,

        "optimization_time_seconds": (
            optimization_time
        ),

        "search_space": SEARCH_SPACE,

        "selected_features": (
            X_train.columns.tolist()
        ),

        "training_classes": (
            objective.labels
        )
    }

    with open(
        RESULTS_DIR /
        f"task9_10_advanced_{experiment}_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(f"\nExperiment: {experiment}")
    print(f"Previous Accuracy: {previous_accuracy:.6f}")
    print(f"Advanced Accuracy: {best_accuracy:.6f}")
    print(f"Previous Macro-F1: {previous_f1:.6f}")
    print(f"Advanced Macro-F1: {best_f1:.6f}")
    print(f"Macro-F1 Improvement: {improvement:.6f}")
    print(f"Best Objective: {best_score:.6f}")
    print(f"Execution Time: {optimization_time:.2f} seconds")
    print("Best Hyperparameters:")

    for name, value in best_params.items():
        print(f"{name}: {value}")

    return summary


def main():

    standard = optimize_experiment(
        emerging=False
    )

    emerging = optimize_experiment(
        emerging=True
    )

    comparison = pd.DataFrame([
        {
            "Experiment": result["experiment"],

            "Previous_Macro_F1": result[
                "previous_validation_macro_f1"
            ],

            "Advanced_Macro_F1": result[
                "advanced_validation_macro_f1"
            ],

            "Improvement": result[
                "macro_f1_improvement"
            ],

            "Recommended_Model": result[
                "recommended_model"
            ]
        }

        for result in [standard, emerging]
    ])

    comparison.to_csv(
        RESULTS_DIR /
        "task9_10_advanced_comparison.csv",
        index=False
    )

    print("\nPSO Comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
