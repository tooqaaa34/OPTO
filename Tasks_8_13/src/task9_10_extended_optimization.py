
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


# Extended PSO configuration
RANDOM_STATE = 42

POPULATION_SIZE = 12
ITERATIONS = 15

INERTIA = 0.7
COGNITIVE = 1.5
SOCIAL = 1.5


# Extended hyperparameter search space
SEARCH_SPACE = {
    "n_estimators": [
        50, 75, 100, 125, 150,
        175, 200, 250, 300
    ],

    "max_depth": [
        None, 5, 8, 10, 15,
        20, 25, 30, 40
    ],

    "min_samples_split": [
        2, 3, 4, 6, 8, 10, 15
    ],

    "min_samples_leaf": [
        1, 2, 3, 4, 5, 8
    ],

    "max_features": [
        "sqrt", "log2", 0.25,
        0.5, 0.75, 1.0
    ],

    "class_weight": [
        None,
        "balanced",
        "balanced_subsample"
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


class ExtendedObjective:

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


    def __call__(self, position):

        params = decode_position(position)

        start = time.perf_counter()

        model = build_classifier(params)

        model.fit(
            self.X_train,
            self.y_train
        )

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

        objective_value = 1.0 - macro_f1

        elapsed = time.perf_counter() - start

        self.records.append({
            "Evaluation": len(self.records) + 1,
            **params,
            "Validation_Accuracy": accuracy,
            "Validation_Macro_F1": macro_f1,
            "Objective": objective_value,
            "Execution_Time_s": elapsed
        })

        return objective_value


def run_extended_pso(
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

    # Preserve the best configuration from the previous search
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
            "Best_Objective": global_best_score,
            "Best_Validation_Macro_F1": (
                1.0 - global_best_score
            ),
            "Mean_Objective": float(
                np.mean(scores)
            )
        })

        print(
            f"Iteration {iteration + 1}/{ITERATIONS}"
            f" | Best Macro-F1: "
            f"{1.0 - global_best_score:.6f}"
            f" | Objective: "
            f"{global_best_score:.6f}",
            flush=True
        )

        if iteration < ITERATIONS - 1:

            r1 = rng.random(
                (POPULATION_SIZE, dimensions)
            )

            r2 = rng.random(
                (POPULATION_SIZE, dimensions)
            )

            velocities = (
                INERTIA * velocities
                + COGNITIVE * r1 * (
                    personal_best_positions
                    - positions
                )
                + SOCIAL * r2 * (
                    global_best_position
                    - positions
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

    experiment = (
        "emerging" if emerging else "standard"
    )

    print("\n" + "=" * 65)

    print(
        f"EXTENDED PSO: {experiment.upper()}"
    )

    print("=" * 65)

    # Read previous optimization results
    previous_path = (
        RESULTS_DIR /
        f"task9_10_{experiment}_summary.json"
    )

    with open(
        previous_path,
        "r",
        encoding="utf-8"
    ) as file:

        previous = json.load(file)

    previous_params = previous[
        "best_hyperparameters"
    ].copy()

    previous_params.setdefault(
        "class_weight",
        None
    )

    previous_f1 = previous[
        "optimized_validation_macro_f1"
    ]

    previous_accuracy = previous[
        "optimized_validation_accuracy"
    ]

    initial_position = encode_parameters(
        previous_params
    )

    X_train, y_train, X_val, y_val = load_data(
        emerging
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    print(
        f"Previous Macro-F1: {previous_f1:.6f}"
    )

    objective = ExtendedObjective(
        X_train,
        y_train,
        X_val,
        y_val
    )

    start = time.perf_counter()

    best_position, best_score, history = (
        run_extended_pso(
            objective,
            initial_position
        )
    )

    optimization_time = (
        time.perf_counter() - start
    )

    best_params = decode_position(
        best_position
    )

    # Train final candidate on historical training data
    best_model = build_classifier(best_params)

    best_model.fit(
        X_train,
        y_train
    )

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

    if not np.isclose(
        best_f1,
        1.0 - best_score
    ):

        raise RuntimeError(
            "Final candidate differs from PSO score."
        )

    if not np.isclose(
        objective.records[0]["Validation_Macro_F1"],
        previous_f1
    ):

        raise RuntimeError(
            "Previous model result could not be reproduced."
        )

    improved = bool(
        best_f1 > previous_f1 + 1e-12
    )

    improvement = float(
        best_f1 - previous_f1
    )

    # Save extended results separately
    pd.DataFrame(objective.records).to_csv(
        RESULTS_DIR /
        f"task9_10_extended_{experiment}_evaluations.csv",
        index=False
    )

    history.to_csv(
        RESULTS_DIR /
        f"task9_10_extended_{experiment}_convergence.csv",
        index=False
    )

    extended_model_name = (
        f"task9_10_extended_{experiment}_optimized.joblib"
    )

    joblib.dump(
        best_model,
        MODELS_DIR / extended_model_name
    )

    # Model selection uses validation performance only
    if improved:

        recommended_model = extended_model_name

    else:

        recommended_model = (
            f"task9_10_{experiment}_optimized.joblib"
        )

    summary = {
        "experiment": experiment,
        "classifier": "Random Forest",
        "algorithm": "Extended PSO",
        "objective_function": "1 - Validation Macro-F1",
        "previous_validation_accuracy": previous_accuracy,
        "previous_validation_macro_f1": previous_f1,
        "extended_validation_accuracy": float(
            best_accuracy
        ),
        "extended_validation_macro_f1": float(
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
        "inertia": INERTIA,
        "cognitive_coefficient": COGNITIVE,
        "social_coefficient": SOCIAL,
        "random_state": RANDOM_STATE,
        "optimization_time_seconds": optimization_time,
        "search_space": SEARCH_SPACE,
        "selected_features": X_train.columns.tolist(),
        "protocol_note": (
            "Additional search performed after the "
            "initial experimental evaluation. "
            "Candidate selection uses historical "
            "validation Macro-F1 only."
        )
    }

    with open(
        RESULTS_DIR /
        f"task9_10_extended_{experiment}_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nBest hyperparameters:")

    for name, value in best_params.items():

        print(f"  {name}: {value}")

    print(
        f"\nPrevious Macro-F1: "
        f"{previous_f1:.6f}"
    )

    print(
        f"Extended Macro-F1: "
        f"{best_f1:.6f}"
    )

    print(
        f"Extended Accuracy: "
        f"{best_accuracy:.6f}"
    )

    print(
        f"Improvement: "
        f"{improvement:.6f}"
    )

    print(
        f"Optimization Time: "
        f"{optimization_time:.2f} seconds"
    )

    print(
        "Recommended model:",
        recommended_model
    )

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
            "Extended_Macro_F1": result[
                "extended_validation_macro_f1"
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
        "task9_10_extended_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print("EXTENDED PSO COMPARISON")

    print("=" * 65)

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    


if __name__ == "__main__":
    main()
