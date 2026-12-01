
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
C_VALUES = [0.01, 0.1, 1.0]
BOOTSTRAP_ITERATIONS = 1000

# Load data
train = pd.read_csv(DATASET_DIR / "train_scaled.csv")
validation = pd.read_csv(DATASET_DIR / "validation_scaled.csv")
new_data = pd.read_csv(DATASET_DIR / "new_data_scaled.csv")

historical_train = pd.concat(
    [train, validation],
    ignore_index=True
)

feature_columns = [
    col for col in train.columns
    if col.startswith("Feature")
]

classes = np.sort(historical_train["class"].unique())

X_hist = historical_train[feature_columns].values
y_hist = historical_train["class"].values

# Define common support using historical training data
support_model = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

support_model.fit(X_hist)

hist_distances, _ = support_model.kneighbors(X_hist)

threshold = np.percentile(
    hist_distances[:, 1],
    97.5
)

new_support_model = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean"
)

new_support_model.fit(X_hist)

# Filter historical training records
hist_mask = hist_distances[:, 1] <= threshold

X_hist_fit = X_hist[hist_mask]
y_hist_fit = y_hist[hist_mask]

if set(classes) != set(np.unique(y_hist_fit)):
    raise ValueError("Historical filtering removed one or more classes")

# Prepare chronological experiments
batch_order = [8, 9, 10]

summary_results = []
prediction_results = []

for test_batch in batch_order:

    previous_batches = list(range(7, test_batch))

    print(f"\nTesting Batch {test_batch}")
    print("Training new batches:", previous_batches)

    new_train = new_data[
        new_data["batch"].isin(previous_batches)
    ].copy()

    new_test = new_data[
        new_data["batch"] == test_batch
    ].copy()

    if new_train.empty or new_test.empty:
        raise ValueError(f"Missing data for Batch {test_batch}")

    X_new_train = new_train[feature_columns].values
    y_new_train = new_train["class"].values

    X_new_test = new_test[feature_columns].values
    y_new_test = new_test["class"].values

    # Common-support filtering
    train_distances, _ = new_support_model.kneighbors(X_new_train)
    test_distances, _ = new_support_model.kneighbors(X_new_test)

    train_mask = train_distances.flatten() <= threshold
    test_mask = test_distances.flatten() <= threshold

    X_new_fit = X_new_train[train_mask]
    y_new_fit = y_new_train[train_mask]

    X_eval = X_new_test[test_mask]
    y_eval = y_new_test[test_mask]

    if len(y_new_fit) == 0 or len(y_eval) == 0:
        raise ValueError(f"No supported records for Batch {test_batch}")

    # Check class availability
    for name, labels in [
        ("New training", y_new_fit),
        ("Evaluation", y_eval)
    ]:
        missing = set(classes) - set(np.unique(labels))

        if missing:
            raise ValueError(
                f"Missing classes in {name} for Batch "
                f"{test_batch}: {sorted(missing)}"
            )

    # Combine historical and previous new batches
    X_fit = np.vstack([X_hist_fit, X_new_fit])
    y_fit = np.concatenate([y_hist_fit, y_new_fit])

    period_fit = np.concatenate([
        np.zeros(len(y_hist_fit)),
        np.ones(len(y_new_fit))
    ])

    # Evaluation period is always new
    period_eval = np.ones(len(y_eval))

    # Balance class-period groups
    weights = np.zeros(len(y_fit))

    for period_id in [0, 1]:
        for class_id in classes:

            mask = (
                (period_fit == period_id) &
                (y_fit == class_id)
            )

            count = mask.sum()

            if count == 0:
                raise ValueError(
                    f"Missing class {class_id} in period {period_id}"
                )

            weights[mask] = 1 / (2 * len(classes) * count)

    # Model A: No interactions
    X_fit_A = np.column_stack([
        X_fit,
        period_fit
    ])

    X_eval_A = np.column_stack([
        X_eval,
        period_eval
    ])

    # Model B: Feature × Period interactions
    X_fit_B = np.column_stack([
        X_fit,
        period_fit,
        X_fit * period_fit[:, None]
    ])

    X_eval_B = np.column_stack([
        X_eval,
        period_eval,
        X_eval * period_eval[:, None]
    ])

    # Test each regularization value
    for C_VALUE in C_VALUES:

        model_A = LogisticRegression(
            C=C_VALUE,
            max_iter=3000,
            solver="lbfgs"
        )

        model_B = LogisticRegression(
            C=C_VALUE,
            max_iter=3000,
            solver="lbfgs"
        )

        model_A.fit(
            X_fit_A,
            y_fit,
            sample_weight=weights
        )

        model_B.fit(
            X_fit_B,
            y_fit,
            sample_weight=weights
        )

        prob_A = model_A.predict_proba(X_eval_A)
        prob_B = model_B.predict_proba(X_eval_B)

        class_to_index = {
            class_id: index
            for index, class_id in enumerate(model_A.classes_)
        }

        true_indices = np.array([
            class_to_index[value]
            for value in y_eval
        ])

        loss_A = -np.log(
            np.clip(
                prob_A[np.arange(len(y_eval)), true_indices],
                1e-15,
                1
            )
        )

        loss_B = -np.log(
            np.clip(
                prob_B[np.arange(len(y_eval)), true_indices],
                1e-15,
                1
            )
        )

        # Balanced log loss across classes
        class_losses_A = []
        class_losses_B = []

        class_indices = []

        for class_id in classes:

            indices = np.where(y_eval == class_id)[0]

            class_losses_A.append(loss_A[indices].mean())
            class_losses_B.append(loss_B[indices].mean())

            class_indices.append(indices)

        balanced_A = np.mean(class_losses_A)
        balanced_B = np.mean(class_losses_B)

        improvement = balanced_A - balanced_B

        # Paired stratified bootstrap within classes
        rng = np.random.default_rng(
            RANDOM_STATE + test_batch
        )

        bootstrap_differences = []

        for _ in range(BOOTSTRAP_ITERATIONS):

            group_differences = []

            for indices in class_indices:

                sampled = rng.choice(
                    indices,
                    size=len(indices),
                    replace=True
                )

                group_differences.append(
                    np.mean(loss_A[sampled] - loss_B[sampled])
                )

            bootstrap_differences.append(
                np.mean(group_differences)
            )

        ci_lower, ci_upper = np.percentile(
            bootstrap_differences,
            [2.5, 97.5]
        )

        summary_results.append({
            "Test_Batch": test_batch,
            "Training_Batches": ",".join(map(str, previous_batches)),
            "C": C_VALUE,
            "Training_Records": len(y_hist_fit) + len(y_new_fit),
            "Evaluation_Records": len(y_eval),
            "Model_A_Balanced_LogLoss": balanced_A,
            "Model_B_Balanced_LogLoss": balanced_B,
            "Improvement_A_minus_B": improvement,
            "CI_Lower": ci_lower,
            "CI_Upper": ci_upper
        })

        prediction_results.append(pd.DataFrame({
            "Test_Batch": test_batch,
            "C": C_VALUE,
            "True_Class": y_eval,
            "Model_A_Loss": loss_A,
            "Model_B_Loss": loss_B,
            "Model_A_Prediction": model_A.predict(X_eval_A),
            "Model_B_Prediction": model_B.predict(X_eval_B)
        }))

        print(
            f"C={C_VALUE} | "
            f"A={balanced_A:.5f} | "
            f"B={balanced_B:.5f} | "
            f"Improvement={improvement:.5f}"
        )

# Save results
summary_df = pd.DataFrame(summary_results)

predictions_df = pd.concat(
    prediction_results,
    ignore_index=True
)

summary_df.to_csv(
    RESULTS_DIR / "scenario_3_rolling_validation_results.csv",
    index=False
)

predictions_df.to_csv(
    RESULTS_DIR / "scenario_3_rolling_validation_predictions.csv",
    index=False
)

print("\nROLLING CHRONOLOGICAL VALIDATION")
print("=" * 65)

print("Common-support percentile: 97.5")
print("Distance threshold:", round(threshold, 4))

print("\nResults:")
print(summary_df.to_string(index=False))

print("\nFiles saved:")
print("scenario_3_rolling_validation_results.csv")
print("scenario_3_rolling_validation_predictions.csv")
