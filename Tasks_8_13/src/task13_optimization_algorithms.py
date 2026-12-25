
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

RANDOM_STATE = 42
TARGET = "class"
SEEDS = [42, 123, 2026]
L2 = 0.001
GD_EPOCHS = 200
SGD_EPOCHS = 150
NEWTON_ITERATIONS = 40
POPULATION_SIZE = 8
META_BUDGET = 40
META_RUNS = len(SEEDS)
FEATURE_PENALTY = 0.01

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "Tasks_6_7" / "datasets"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if TARGET not in frame.columns:
        raise ValueError(f"Missing target column in {filename}")

    if frame.empty or frame.isnull().any().any():
        raise ValueError(f"Empty data or missing values in {filename}")

    return frame


train = load_data("train_selected.csv")
validation = load_data("validation_selected.csv")
test = load_data("test_selected.csv")

FEATURES = [
    column for column in train.columns
    if column != TARGET
]

if not FEATURES:
    raise ValueError("No selected features found.")

if not (
    train.columns.tolist()
    == validation.columns.tolist()
    == test.columns.tolist()
):
    raise ValueError(
        "Training, validation and test columns or order do not match."
    )

for name, frame in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:
    values = frame[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains non-finite feature values."
        )

X_TRAIN = train[FEATURES].to_numpy(dtype=float)
X_VAL = validation[FEATURES].to_numpy(dtype=float)
X_TEST = test[FEATURES].to_numpy(dtype=float)

y_train = train[TARGET].to_numpy()
y_val = validation[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

CLASSES = np.sort(np.unique(y_train))

if len(CLASSES) < 2:
    raise ValueError(
        "At least two training classes are required."
    )

if not np.array_equal(
    CLASSES,
    np.sort(np.unique(y_val))
):
    raise ValueError(
        "Training and validation classes must match."
    )

if not set(np.unique(y_test)).issubset(set(CLASSES)):
    raise ValueError(
        "Test contains a class absent from training."
    )

CLASS_MAP = {
    label: index
    for index, label in enumerate(CLASSES)
}

Y_TRAIN = np.eye(len(CLASSES))[
    np.array([CLASS_MAP[value] for value in y_train])
]

Y_VAL = np.eye(len(CLASSES))[
    np.array([CLASS_MAP[value] for value in y_val])
]


def softmax(values):
    shifted = values - np.max(
        values,
        axis=1,
        keepdims=True
    )

    exp_values = np.exp(shifted)

    return exp_values / exp_values.sum(
        axis=1,
        keepdims=True
    )


def add_bias(values):
    return np.column_stack([
        np.ones(len(values)),
        values
    ])


def predict_softmax(values, weights):
    return CLASSES[
        np.argmax(
            softmax(add_bias(values) @ weights),
            axis=1
        )
    ]


def classification_metrics(actual, predicted):
    return {
        "Accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "Macro_Precision": float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "Macro_Recall": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "Macro_F1": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        )
    }


def macro_f1(actual, predicted):
    return float(
        f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )
    )


def softmax_loss(X, Y, weights):
    probabilities = np.clip(
        softmax(X @ weights),
        1e-12,
        1.0
    )

    loss = -np.mean(
        np.sum(
            Y * np.log(probabilities),
            axis=1
        )
    )

    return float(
        loss + L2 * np.sum(weights[1:] ** 2) / 2
    )


def gradient(X, Y, weights):
    probabilities = softmax(X @ weights)

    result = (
        X.T @ (probabilities - Y)
    ) / len(X)

    result[1:] += L2 * weights[1:]

    return result


def initial_weights(seed):
    rng = np.random.default_rng(seed)

    return rng.normal(
        0.0,
        0.001,
        (
            X_TRAIN.shape[1] + 1,
            len(CLASSES)
        )
    )


def run_gradient_descent(learning_rate, seed):
    X = add_bias(X_TRAIN)
    V = add_bias(X_VAL)

    weights = initial_weights(seed)

    best_weights = weights.copy()

    best_f1 = macro_f1(
        y_val,
        predict_softmax(X_VAL, weights)
    )

    best_loss = softmax_loss(
        V,
        Y_VAL,
        weights
    )

    history = []

    start_time = time.perf_counter()

    for epoch in range(1, GD_EPOCHS + 1):

        weights -= (
            learning_rate
            * gradient(X, Y_TRAIN, weights)
        )

        train_loss = softmax_loss(
            X,
            Y_TRAIN,
            weights
        )

        val_loss = softmax_loss(
            V,
            Y_VAL,
            weights
        )

        val_f1 = macro_f1(
            y_val,
            predict_softmax(X_VAL, weights)
        )

        history.append({
            "Iteration": epoch,
            "Cumulative_Evaluations": epoch,
            "Training_Loss": train_loss,
            "Validation_Loss": val_loss,
            "Validation_Macro_F1": val_f1
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_weights = weights.copy()
            best_loss = val_loss

    elapsed = time.perf_counter() - start_time

    return (
        best_weights,
        best_f1,
        best_loss,
        GD_EPOCHS,
        elapsed,
        history
    )


def run_sgd(learning_rate, batch_size, seed):
    rng = np.random.default_rng(seed)

    X = add_bias(X_TRAIN)
    V = add_bias(X_VAL)

    weights = initial_weights(seed)

    best_weights = weights.copy()

    best_f1 = macro_f1(
        y_val,
        predict_softmax(X_VAL, weights)
    )

    best_loss = softmax_loss(
        V,
        Y_VAL,
        weights
    )

    history = []

    start_time = time.perf_counter()

    for epoch in range(1, SGD_EPOCHS + 1):

        indices = rng.permutation(len(X))

        for start_index in range(
            0,
            len(X),
            batch_size
        ):

            batch_indices = indices[
                start_index:start_index + batch_size
            ]

            weights -= (
                learning_rate
                * gradient(
                    X[batch_indices],
                    Y_TRAIN[batch_indices],
                    weights
                )
            )

        train_loss = softmax_loss(
            X,
            Y_TRAIN,
            weights
        )

        val_loss = softmax_loss(
            V,
            Y_VAL,
            weights
        )

        val_f1 = macro_f1(
            y_val,
            predict_softmax(X_VAL, weights)
        )

        history.append({
            "Iteration": epoch,
            "Cumulative_Evaluations": epoch,
            "Training_Loss": train_loss,
            "Validation_Loss": val_loss,
            "Validation_Macro_F1": val_f1
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_weights = weights.copy()
            best_loss = val_loss

    elapsed = time.perf_counter() - start_time

    return (
        best_weights,
        best_f1,
        best_loss,
        SGD_EPOCHS,
        elapsed,
        history
    )


def softmax_hessian(X, probabilities):
    feature_count = X.shape[1]
    class_count = probabilities.shape[1]

    class_covariance = (
        -probabilities[:, :, None]
        * probabilities[:, None, :]
    )

    diagonal = np.arange(class_count)

    class_covariance[
        :,
        diagonal,
        diagonal
    ] += probabilities

    hessian = np.einsum(
        "ni,nj,nab->iajb",
        X,
        X,
        class_covariance,
        optimize=True
    ) / len(X)

    hessian = hessian.transpose(
        1, 0, 3, 2
    ).reshape(
        feature_count * class_count,
        feature_count * class_count
    )

    regularized_indices = np.concatenate([
        class_index * feature_count
        + np.arange(1, feature_count)
        for class_index in range(class_count)
    ])

    hessian[
        regularized_indices,
        regularized_indices
    ] += L2

    return hessian


def run_newton(damping, seed):
    X = add_bias(X_TRAIN)
    V = add_bias(X_VAL)

    weights = initial_weights(seed)

    best_weights = weights.copy()

    best_f1 = macro_f1(
        y_val,
        predict_softmax(X_VAL, weights)
    )

    best_loss = softmax_loss(
        V,
        Y_VAL,
        weights
    )

    history = []

    start_time = time.perf_counter()

    completed = 0

    for iteration in range(
        1,
        NEWTON_ITERATIONS + 1
    ):

        probabilities = softmax(X @ weights)

        grad = gradient(
            X,
            Y_TRAIN,
            weights
        )

        hessian = softmax_hessian(
            X,
            probabilities
        )

        hessian += damping * np.eye(
            hessian.shape[0]
        )

        gradient_vector = grad.flatten(
            order="F"
        )

        try:
            delta_vector = np.linalg.solve(
                hessian,
                gradient_vector
            )

        except np.linalg.LinAlgError:
            delta_vector = np.linalg.lstsq(
                hessian,
                gradient_vector,
                rcond=None
            )[0]

        delta = delta_vector.reshape(
            weights.shape,
            order="F"
        )

        old_loss = softmax_loss(
            X,
            Y_TRAIN,
            weights
        )

        step_size = 1.0
        accepted = False

        while step_size >= 1e-7:

            candidate = (
                weights - step_size * delta
            )

            candidate_loss = softmax_loss(
                X,
                Y_TRAIN,
                candidate
            )

            if (
                np.isfinite(candidate_loss)
                and candidate_loss <= old_loss - 1e-12
            ):
                weights = candidate
                accepted = True
                break

            step_size *= 0.5

        if not accepted:
            break

        completed = iteration

        train_loss = softmax_loss(
            X,
            Y_TRAIN,
            weights
        )

        val_loss = softmax_loss(
            V,
            Y_VAL,
            weights
        )

        val_f1 = macro_f1(
            y_val,
            predict_softmax(X_VAL, weights)
        )

        history.append({
            "Iteration": iteration,
            "Cumulative_Evaluations": iteration,
            "Training_Loss": train_loss,
            "Validation_Loss": val_loss,
            "Validation_Macro_F1": val_f1,
            "Step_Size": step_size,
            "Gradient_Norm": float(
                np.linalg.norm(grad)
            )
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_weights = weights.copy()
            best_loss = val_loss

        if np.linalg.norm(step_size * delta) < 1e-7:
            break

    elapsed = time.perf_counter() - start_time

    return (
        best_weights,
        best_f1,
        best_loss,
        completed,
        elapsed,
        history
    )


gradient_configurations = []

for learning_rate in [0.01, 0.05, 0.1, 0.5]:
    gradient_configurations.append({
        "Optimizer": "Gradient Descent",
        "Learning_Rate": learning_rate,
        "Batch_Size": None,
        "Damping": None
    })

for learning_rate in [0.01, 0.05, 0.1]:
    for batch_size in [32, 64, 128]:
        gradient_configurations.append({
            "Optimizer": "Stochastic Gradient Descent",
            "Learning_Rate": learning_rate,
            "Batch_Size": batch_size,
            "Damping": None
        })

for damping in [0.0001, 0.001, 0.01, 0.1]:
    gradient_configurations.append({
        "Optimizer": "Newton Method",
        "Learning_Rate": None,
        "Batch_Size": None,
        "Damping": damping
    })


gradient_runs = []
gradient_histories = []
gradient_models = {}

print("\nTASK 13: GD, SGD AND NEWTON METHOD")
print("=" * 72)

for config in gradient_configurations:

    config_id = (
        f"{config['Optimizer']}_"
        f"LR{config['Learning_Rate']}_"
        f"Batch{config['Batch_Size']}_"
        f"Damping{config['Damping']}"
    )

    for seed in SEEDS:

        if config["Optimizer"] == "Gradient Descent":

            result = run_gradient_descent(
                config["Learning_Rate"],
                seed
            )

        elif config["Optimizer"] == "Stochastic Gradient Descent":

            result = run_sgd(
                config["Learning_Rate"],
                config["Batch_Size"],
                seed
            )

        else:

            result = run_newton(
                config["Damping"],
                seed
            )

        (
            weights,
            val_f1,
            val_loss,
            iterations,
            elapsed,
            history
        ) = result

        gradient_models[
            (config_id, seed)
        ] = weights

        gradient_runs.append({
            **config,
            "Config_ID": config_id,
            "Seed": seed,
            "Validation_Macro_F1": val_f1,
            "Best_Validation_Loss": val_loss,
            "Iterations_Completed": iterations,
            "Execution_Time_Seconds": elapsed
        })

        for item in history:
            gradient_histories.append({
                **config,
                "Config_ID": config_id,
                "Seed": seed,
                **item
            })

        print(
            f"{config['Optimizer']} | "
            f"LR={config['Learning_Rate']} | "
            f"Batch={config['Batch_Size']} | "
            f"Damping={config['Damping']} | "
            f"Seed={seed} | "
            f"Validation F1={val_f1:.5f} | "
            f"Time={elapsed:.3f}s",
            flush=True
        )


gradient_runs_df = pd.DataFrame(gradient_runs)
gradient_history_df = pd.DataFrame(gradient_histories)

group_columns = [
    "Optimizer",
    "Learning_Rate",
    "Batch_Size",
    "Damping"
]

gradient_validation_summary = (
    gradient_runs_df
    .groupby(
        group_columns,
        dropna=False
    )
    .agg(
        Mean_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "mean"
        ),
        Std_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "std"
        ),
        Mean_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "mean"
        ),
        Std_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "std"
        ),
        Mean_Iterations_Completed=(
            "Iterations_Completed",
            "mean"
        )
    )
    .reset_index()
)

best_configs = (
    gradient_validation_summary
    .sort_values(
        ["Optimizer", "Mean_Validation_Macro_F1"],
        ascending=[True, False]
    )
    .groupby(
        "Optimizer",
        as_index=False
    )
    .first()
)

best_gradient_rows = []
best_gradient_histories = []

for _, best_config in best_configs.iterrows():

    matching = gradient_runs_df[
        gradient_runs_df["Optimizer"]
        == best_config["Optimizer"]
    ].copy()

    for column in [
        "Learning_Rate",
        "Batch_Size",
        "Damping"
    ]:

        value = best_config[column]

        if pd.isna(value):
            matching = matching[
                matching[column].isna()
            ]
        else:
            matching = matching[
                matching[column] == value
            ]

    config_id = matching.iloc[0]["Config_ID"]

    for _, run in matching.iterrows():

        weights = gradient_models[
            (config_id, int(run["Seed"]))
        ]

        predictions = predict_softmax(
            X_TEST,
            weights
        )

        metrics = classification_metrics(
            y_test,
            predictions
        )

        best_gradient_rows.append({
            **run.to_dict(),
            **{
                f"Test_{key}": value
                for key, value in metrics.items()
            }
        })

    selected_history = gradient_history_df[
        gradient_history_df["Config_ID"] == config_id
    ]

    best_gradient_histories.extend(
        selected_history.to_dict("records")
    )


best_gradient_runs_df = pd.DataFrame(
    best_gradient_rows
)

best_gradient_summary = (
    best_gradient_runs_df
    .groupby("Optimizer")
    .agg(
        Mean_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "mean"
        ),
        Std_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "std"
        ),
        Mean_Test_Accuracy=(
            "Test_Accuracy",
            "mean"
        ),
        Std_Test_Accuracy=(
            "Test_Accuracy",
            "std"
        ),
        Mean_Test_Macro_Precision=(
            "Test_Macro_Precision",
            "mean"
        ),
        Mean_Test_Macro_Recall=(
            "Test_Macro_Recall",
            "mean"
        ),
        Mean_Test_Macro_F1=(
            "Test_Macro_F1",
            "mean"
        ),
        Std_Test_Macro_F1=(
            "Test_Macro_F1",
            "std"
        ),
        Mean_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "mean"
        ),
        Std_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "std"
        ),
        Mean_Iterations_Completed=(
            "Iterations_Completed",
            "mean"
        )
    )
    .reset_index()
)

best_gradient_summary = best_gradient_summary.merge(
    best_configs,
    on="Optimizer",
    suffixes=("", "_Selected")
)

gradient_runs_df.to_csv(
    RESULTS_DIR / "task13_gradient_optimizer_runs.csv",
    index=False
)

gradient_validation_summary.to_csv(
    RESULTS_DIR / "task13_gradient_optimizer_validation_comparison.csv",
    index=False
)

best_gradient_runs_df.to_csv(
    RESULTS_DIR / "task13_gradient_optimizer_selected_runs.csv",
    index=False
)

best_gradient_summary.to_csv(
    RESULTS_DIR / "task13_gradient_optimizer_comparison.csv",
    index=False
)

gradient_history_df.to_csv(
    RESULTS_DIR / "task13_gradient_convergence.csv",
    index=False
)


fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

for axis, optimizer in zip(
    axes,
    [
        "Gradient Descent",
        "Stochastic Gradient Descent",
        "Newton Method"
    ]
):

    row = best_configs[
        best_configs["Optimizer"] == optimizer
    ].iloc[0]

    selected = gradient_history_df[
        gradient_history_df["Optimizer"] == optimizer
    ]

    for column in [
        "Learning_Rate",
        "Batch_Size",
        "Damping"
    ]:

        if pd.notna(row[column]):
            selected = selected[
                selected[column] == row[column]
            ]

    for seed in SEEDS:

        curve = selected[
            selected["Seed"] == seed
        ]

        axis.plot(
            curve["Iteration"],
            curve["Validation_Macro_F1"],
            label=f"Seed {seed}"
        )

    axis.set_title(optimizer)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Validation Macro-F1")
    axis.grid(alpha=0.25)
    axis.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "task13_gradient_convergence.png",
    dpi=160
)

plt.close(fig)


def make_classifier(seed):
    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed
    )


def evaluate_mask(mask):
    selected_indices = np.flatnonzero(mask)

    if len(selected_indices) == 0:
        return -1.0, 0.0

    model = make_classifier(RANDOM_STATE)

    model.fit(
        X_TRAIN[:, selected_indices],
        y_train
    )

    prediction = model.predict(
        X_VAL[:, selected_indices]
    )

    score = macro_f1(
        y_val,
        prediction
    )

    fitness = (
        score
        - FEATURE_PENALTY
        * len(selected_indices)
        / len(FEATURES)
    )

    return float(fitness), float(score)


def repair_mask(mask, rng):
    repaired = np.asarray(
        mask,
        dtype=bool
    ).copy()

    if not repaired.any():
        repaired[rng.integers(len(repaired))] = True

    return repaired


def run_ga(seed):
    rng = np.random.default_rng(seed)
    feature_count = len(FEATURES)

    population = [
        repair_mask(
            rng.random(feature_count) < 0.5,
            rng
        )
        for _ in range(POPULATION_SIZE)
    ]

    best_mask = None
    best_fitness = -np.inf
    best_f1 = 0.0

    history = []
    evaluations = 0

    for generation in range(1, 6):

        fitness_values = []

        for mask in population:

            fitness, score = evaluate_mask(mask)

            evaluations += 1
            fitness_values.append(fitness)

            if fitness > best_fitness:
                best_fitness = fitness
                best_f1 = score
                best_mask = mask.copy()

        ranked = np.argsort(
            fitness_values
        )[::-1]

        history.append({
            "Iteration": generation,
            "Cumulative_Objective_Evaluations": evaluations,
            "Best_Fitness": best_fitness,
            "Best_Validation_Macro_F1": best_f1,
            "Mean_Fitness": float(
                np.mean(fitness_values)
            )
        })

        if generation == 5:
            break

        children = [
            population[index].copy()
            for index in ranked[:2]
        ]

        while len(children) < POPULATION_SIZE:

            candidates_a = rng.choice(
                POPULATION_SIZE,
                size=3,
                replace=False
            )

            candidates_b = rng.choice(
                POPULATION_SIZE,
                size=3,
                replace=False
            )

            parent_a = population[
                max(
                    candidates_a,
                    key=lambda index: fitness_values[index]
                )
            ]

            parent_b = population[
                max(
                    candidates_b,
                    key=lambda index: fitness_values[index]
                )
            ]

            if rng.random() < 0.9:
                child = np.where(
                    rng.random(feature_count) < 0.5,
                    parent_a,
                    parent_b
                )
            else:
                child = parent_a.copy()

            child ^= (
                rng.random(feature_count)
                < (1 / feature_count)
            )

            children.append(
                repair_mask(child, rng)
            )

        population = children

    return (
        best_mask,
        best_fitness,
        best_f1,
        history,
        evaluations
    )


def run_pso(seed):
    rng = np.random.default_rng(seed)
    feature_count = len(FEATURES)

    particles = rng.random(
        (POPULATION_SIZE, feature_count)
    ) < 0.5

    velocities = np.zeros(
        (POPULATION_SIZE, feature_count)
    )

    personal_best = particles.copy()

    personal_scores = np.full(
        POPULATION_SIZE,
        -np.inf
    )

    global_best = None
    global_fitness = -np.inf
    global_f1 = 0.0

    history = []
    evaluations = 0

    for iteration in range(1, 6):

        fitness_values = []

        for index in range(POPULATION_SIZE):

            mask = repair_mask(
                particles[index],
                rng
            )

            fitness, score = evaluate_mask(mask)

            evaluations += 1
            fitness_values.append(fitness)

            if fitness > personal_scores[index]:
                personal_scores[index] = fitness
                personal_best[index] = mask.copy()

            if fitness > global_fitness:
                global_fitness = fitness
                global_f1 = score
                global_best = mask.copy()

        history.append({
            "Iteration": iteration,
            "Cumulative_Objective_Evaluations": evaluations,
            "Best_Fitness": global_fitness,
            "Best_Validation_Macro_F1": global_f1,
            "Mean_Fitness": float(
                np.mean(fitness_values)
            )
        })

        if iteration == 5:
            break

        r1 = rng.random(
            (POPULATION_SIZE, feature_count)
        )

        r2 = rng.random(
            (POPULATION_SIZE, feature_count)
        )

        velocities = (
            0.7 * velocities
            + 1.5 * r1 * (
                personal_best.astype(float)
                - particles.astype(float)
            )
            + 1.5 * r2 * (
                global_best.astype(float)[None, :]
                - particles.astype(float)
            )
        )

        velocities = np.clip(
            velocities,
            -6,
            6
        )

        probabilities = 1.0 / (
            1.0 + np.exp(-velocities)
        )

        particles = (
            rng.random(
                (POPULATION_SIZE, feature_count)
            ) < probabilities
        )

    return (
        global_best,
        global_fitness,
        global_f1,
        history,
        evaluations
    )


def run_sa(seed):
    rng = np.random.default_rng(seed)
    feature_count = len(FEATURES)

    current = repair_mask(
        rng.random(feature_count) < 0.5,
        rng
    )

    current_fitness, current_f1 = evaluate_mask(
        current
    )

    best_mask = current.copy()
    best_fitness = current_fitness
    best_f1 = current_f1

    history = [{
        "Iteration": 1,
        "Cumulative_Objective_Evaluations": 1,
        "Best_Fitness": best_fitness,
        "Best_Validation_Macro_F1": best_f1,
        "Mean_Fitness": current_fitness
    }]

    evaluations = 1

    for iteration in range(2, META_BUDGET + 1):

        candidate = current.copy()

        flip_count = int(
            rng.integers(
                1,
                max(2, feature_count // 4) + 1
            )
        )

        indices = rng.choice(
            feature_count,
            size=flip_count,
            replace=False
        )

        candidate[indices] = ~candidate[indices]

        candidate = repair_mask(
            candidate,
            rng
        )

        candidate_fitness, candidate_f1 = evaluate_mask(
            candidate
        )

        evaluations += 1

        temperature = (
            0.1
            * (0.03 / 0.1) ** (
                (iteration - 1) / (META_BUDGET - 1)
            )
        )

        difference = (
            candidate_fitness - current_fitness
        )

        if (
            difference > 0
            or rng.random() < np.exp(
                np.clip(
                    difference / temperature,
                    -50,
                    0
                )
            )
        ):

            current = candidate
            current_fitness = candidate_fitness
            current_f1 = candidate_f1

        if current_fitness > best_fitness:
            best_fitness = current_fitness
            best_f1 = current_f1
            best_mask = current.copy()

        history.append({
            "Iteration": iteration,
            "Cumulative_Objective_Evaluations": evaluations,
            "Best_Fitness": best_fitness,
            "Best_Validation_Macro_F1": best_f1,
            "Mean_Fitness": current_fitness
        })

    return (
        best_mask,
        best_fitness,
        best_f1,
        history,
        evaluations
    )


meta_algorithms = {
    "Genetic Algorithm": run_ga,
    "Particle Swarm Optimization": run_pso,
    "Simulated Annealing": run_sa
}

meta_runs = []
meta_histories = []
selected_feature_rows = []

print("\nTASK 13: GA, PSO AND SA FEATURE SELECTION")
print("=" * 72)

for algorithm, function in meta_algorithms.items():

    for seed in SEEDS:

        start_time = time.perf_counter()

        (
            mask,
            fitness,
            search_f1,
            history,
            evaluations
        ) = function(seed)

        elapsed = time.perf_counter() - start_time

        if evaluations != META_BUDGET:
            raise RuntimeError(
                f"{algorithm} used {evaluations} objective evaluations; "
                f"expected {META_BUDGET}."
            )

        selected_indices = np.flatnonzero(mask)

        model = make_classifier(seed)

        model.fit(
            X_TRAIN[:, selected_indices],
            y_train
        )

        validation_prediction = model.predict(
            X_VAL[:, selected_indices]
        )

        validation_metrics = classification_metrics(
            y_val,
            validation_prediction
        )

        test_prediction = model.predict(
            X_TEST[:, selected_indices]
        )

        test_metrics = classification_metrics(
            y_test,
            test_prediction
        )

        meta_runs.append({
            "Algorithm": algorithm,
            "Seed": seed,
            "Validation_Accuracy": validation_metrics["Accuracy"],
            "Validation_Macro_Precision": validation_metrics["Macro_Precision"],
            "Validation_Macro_Recall": validation_metrics["Macro_Recall"],
            "Validation_Macro_F1": validation_metrics["Macro_F1"],
            "Search_Best_Validation_Macro_F1": search_f1,
            "Fitness": fitness,
            "Test_Accuracy": test_metrics["Accuracy"],
            "Test_Macro_Precision": test_metrics["Macro_Precision"],
            "Test_Macro_Recall": test_metrics["Macro_Recall"],
            "Test_Macro_F1": test_metrics["Macro_F1"],
            "Selected_Features": len(selected_indices),
            "Execution_Time_Seconds": elapsed,
            "Objective_Evaluations": evaluations
        })

        for item in history:
            meta_histories.append({
                "Algorithm": algorithm,
                "Seed": seed,
                **item
            })

        for feature, selected in zip(FEATURES, mask):
            selected_feature_rows.append({
                "Algorithm": algorithm,
                "Seed": seed,
                "Feature": feature,
                "Selected": int(selected)
            })

        print(
            f"{algorithm} | "
            f"Seed={seed} | "
            f"Validation F1={validation_metrics['Macro_F1']:.5f} | "
            f"Test F1={test_metrics['Macro_F1']:.5f} | "
            f"Features={len(selected_indices)} | "
            f"Evaluations={evaluations} | "
            f"Time={elapsed:.3f}s",
            flush=True
        )


meta_runs_df = pd.DataFrame(meta_runs)
meta_history_df = pd.DataFrame(meta_histories)

meta_summary = (
    meta_runs_df
    .groupby("Algorithm")
    .agg(
        Mean_Validation_Accuracy=(
            "Validation_Accuracy",
            "mean"
        ),
        Std_Validation_Accuracy=(
            "Validation_Accuracy",
            "std"
        ),
        Mean_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "mean"
        ),
        Std_Validation_Macro_F1=(
            "Validation_Macro_F1",
            "std"
        ),
        Mean_Test_Accuracy=(
            "Test_Accuracy",
            "mean"
        ),
        Std_Test_Accuracy=(
            "Test_Accuracy",
            "std"
        ),
        Mean_Test_Macro_F1=(
            "Test_Macro_F1",
            "mean"
        ),
        Std_Test_Macro_F1=(
            "Test_Macro_F1",
            "std"
        ),
        Mean_Selected_Features=(
            "Selected_Features",
            "mean"
        ),
        Std_Selected_Features=(
            "Selected_Features",
            "std"
        ),
        Mean_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "mean"
        ),
        Std_Execution_Time_Seconds=(
            "Execution_Time_Seconds",
            "std"
        ),
        Objective_Evaluations_Per_Run=(
            "Objective_Evaluations",
            "first"
        ),
        Runs=("Seed", "count")
    )
    .reset_index()
)


baseline_runs = []

for seed in SEEDS:

    start_time = time.perf_counter()

    baseline_model = make_classifier(seed)

    baseline_model.fit(
        X_TRAIN,
        y_train
    )

    elapsed = time.perf_counter() - start_time

    validation_prediction = baseline_model.predict(
        X_VAL
    )

    test_prediction = baseline_model.predict(
        X_TEST
    )

    validation_metrics = classification_metrics(
        y_val,
        validation_prediction
    )

    test_metrics = classification_metrics(
        y_test,
        test_prediction
    )

    baseline_runs.append({
        "Algorithm": "All Features Baseline",
        "Seed": seed,
        "Validation_Accuracy": validation_metrics["Accuracy"],
        "Validation_Macro_F1": validation_metrics["Macro_F1"],
        "Test_Accuracy": test_metrics["Accuracy"],
        "Test_Macro_F1": test_metrics["Macro_F1"],
        "Selected_Features": len(FEATURES),
        "Execution_Time_Seconds": elapsed,
        "Objective_Evaluations": 0
    })


baseline_df = pd.DataFrame(baseline_runs)

baseline_row = {
    "Algorithm": "All Features Baseline",
    "Mean_Validation_Accuracy": baseline_df["Validation_Accuracy"].mean(),
    "Std_Validation_Accuracy": baseline_df["Validation_Accuracy"].std(),
    "Mean_Validation_Macro_F1": baseline_df["Validation_Macro_F1"].mean(),
    "Std_Validation_Macro_F1": baseline_df["Validation_Macro_F1"].std(),
    "Mean_Test_Accuracy": baseline_df["Test_Accuracy"].mean(),
    "Std_Test_Accuracy": baseline_df["Test_Accuracy"].std(),
    "Mean_Test_Macro_F1": baseline_df["Test_Macro_F1"].mean(),
    "Std_Test_Macro_F1": baseline_df["Test_Macro_F1"].std(),
    "Mean_Selected_Features": baseline_df["Selected_Features"].mean(),
    "Std_Selected_Features": baseline_df["Selected_Features"].std(),
    "Mean_Execution_Time_Seconds": baseline_df["Execution_Time_Seconds"].mean(),
    "Std_Execution_Time_Seconds": baseline_df["Execution_Time_Seconds"].std(),
    "Objective_Evaluations_Per_Run": 0,
    "Runs": len(SEEDS)
}

meta_summary = pd.concat(
    [
        pd.DataFrame([baseline_row]),
        meta_summary
    ],
    ignore_index=True
)


meta_runs_df.to_csv(
    RESULTS_DIR / "task13_metaheuristic_runs.csv",
    index=False
)

baseline_df.to_csv(
    RESULTS_DIR / "task13_metaheuristic_baseline_runs.csv",
    index=False
)

meta_summary.to_csv(
    RESULTS_DIR / "task13_metaheuristic_comparison.csv",
    index=False
)

meta_history_df.to_csv(
    RESULTS_DIR / "task13_metaheuristic_convergence.csv",
    index=False
)

pd.DataFrame(selected_feature_rows).to_csv(
    RESULTS_DIR / "task13_selected_features.csv",
    index=False
)


fig, axis = plt.subplots(
    figsize=(11, 6)
)

for algorithm in meta_algorithms:

    for seed in SEEDS:

        curve = meta_history_df[
            (meta_history_df["Algorithm"] == algorithm)
            & (meta_history_df["Seed"] == seed)
        ]

        axis.plot(
            curve["Cumulative_Objective_Evaluations"],
            curve["Best_Fitness"],
            label=f"{algorithm} - Seed {seed}",
            alpha=0.75
        )

axis.set_xlabel(
    "Cumulative Objective Function Evaluations"
)

axis.set_ylabel(
    "Best Validation Fitness"
)

axis.set_title(
    "Task 13 - GA, PSO and SA Convergence Under Equal Evaluation Budgets"
)

axis.set_xlim(1, META_BUDGET)
axis.grid(alpha=0.25)
axis.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "task13_metaheuristic_convergence.png",
    dpi=160
)

plt.close(fig)


best_meta = (
    meta_summary[
        meta_summary["Algorithm"] != "All Features Baseline"
    ]
    .sort_values(
        "Mean_Validation_Macro_F1",
        ascending=False
    )
    .iloc[0]
)

best_gradient_validation = (
    gradient_validation_summary
    .sort_values(
        "Mean_Validation_Macro_F1",
        ascending=False
    )
    .iloc[0]
)


metadata = {
    "task": 13,
    "dataset": (
        "Historical selected-feature train, validation "
        "and test datasets from Tasks 6-7"
    ),
    "training_records": int(len(train)),
    "validation_records": int(len(validation)),
    "test_records": int(len(test)),
    "selected_input_features": FEATURES,
    "classes": [
        str(value)
        for value in CLASSES
    ],
    "test_policy": (
        "Test data is not used by either optimization objective "
        "or configuration selection. Test metrics are calculated "
        "only after validation-based configuration or feature-subset selection."
    ),
    "gradient_methods": {
        "classifier": "Multinomial Softmax Regression",
        "regularization_l2": L2,
        "seeds": SEEDS,
        "selection_rule": (
            "Highest mean validation Macro-F1 across the three seeds "
            "for each optimizer; test evaluation is restricted to "
            "that selected setting."
        ),
        "Gradient Descent": {
            "learning_rates": [0.01, 0.05, 0.1, 0.5],
            "maximum_epochs": GD_EPOCHS,
            "batch_size": "Full training set"
        },
        "Stochastic Gradient Descent": {
            "learning_rates": [0.01, 0.05, 0.1],
            "batch_sizes": [32, 64, 128],
            "maximum_epochs": SGD_EPOCHS
        },
        "Newton Method": {
            "damping_values": [0.0001, 0.001, 0.01, 0.1],
            "maximum_iterations": NEWTON_ITERATIONS,
            "line_search": "Backtracking with step halving",
            "hessian_vectorization": (
                "Class-major parameter indexing consistent "
                "with column-major vectorization"
            )
        }
    },
    "metaheuristics": {
        "classifier": (
            "LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)"
        ),
        "objective": (
            "Validation Macro-F1 - "
            "0.01 * selected_feature_count / total_feature_count"
        ),
        "feature_penalty": FEATURE_PENALTY,
        "same_training_validation_data_and_classifier": True,
        "population_or_swarm_size": POPULATION_SIZE,
        "objective_evaluation_budget_per_run": META_BUDGET,
        "runs_per_algorithm": META_RUNS,
        "seeds": SEEDS,
        "Genetic Algorithm": {
            "population_size": POPULATION_SIZE,
            "generations": 5,
            "crossover_probability": 0.9,
            "mutation_probability_per_bit": 1 / len(FEATURES),
            "selection": "Tournament size 3",
            "elitism": 2
        },
        "Particle Swarm Optimization": {
            "swarm_size": POPULATION_SIZE,
            "iterations": 5,
            "inertia": 0.7,
            "cognitive_coefficient": 1.5,
            "social_coefficient": 1.5,
            "velocity_limits": [-6, 6],
            "binary_transfer": "Sigmoid"
        },
        "Simulated Annealing": {
            "objective_evaluations": META_BUDGET,
            "initial_temperature": 0.1,
            "final_temperature": 0.03,
            "cooling_schedule": "Geometric",
            "neighborhood": "Random feature bit flips"
        }
    },
    "stability": (
        "Mean and sample standard deviation are calculated "
        "over three independent random seeds for every optimizer "
        "and the repeated baseline."
    ),
    "best_gradient_validation_setting": {
        key: (
            None if pd.isna(value)
            else float(value)
            if isinstance(value, (np.floating, float))
            else int(value)
            if isinstance(value, (np.integer, int))
            else str(value)
        )
        for key, value in best_gradient_validation.to_dict().items()
    },
    "best_metaheuristic_by_validation_macro_f1": str(
        best_meta["Algorithm"]
    ),
    "best_metaheuristic_mean_validation_macro_f1": float(
        best_meta["Mean_Validation_Macro_F1"]
    ),
    "outputs": [
        "task13_gradient_optimizer_runs.csv",
        "task13_gradient_optimizer_validation_comparison.csv",
        "task13_gradient_optimizer_selected_runs.csv",
        "task13_gradient_optimizer_comparison.csv",
        "task13_gradient_convergence.csv",
        "task13_gradient_convergence.png",
        "task13_metaheuristic_runs.csv",
        "task13_metaheuristic_baseline_runs.csv",
        "task13_metaheuristic_comparison.csv",
        "task13_metaheuristic_convergence.csv",
        "task13_metaheuristic_convergence.png",
        "task13_selected_features.csv"
    ]
}

with open(
    RESULTS_DIR / "task13_run_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 72)
print("TASK 13 COMPLETED")
print("=" * 72)

print("\nSelected gradient optimizer settings:")

print(
    best_gradient_summary.to_string(index=False)
)

print("\nMetaheuristic comparison:")

print(
    meta_summary.to_string(index=False)
)

print(
    f"\nEqual objective evaluations per metaheuristic run: {META_BUDGET}"
)

print(
    f"Independent runs per algorithm: {META_RUNS}"
)

print(
    f"Best metaheuristic by validation Macro-F1: {best_meta['Algorithm']}"
)

print(
    "Test metrics were generated only after validation-based selection."
)
