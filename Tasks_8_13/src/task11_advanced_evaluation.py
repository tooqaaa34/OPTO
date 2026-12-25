

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support
)




PART3_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PART3_DIR.parent

DATA_DIR = PROJECT_DIR / "Tasks_6_7" / "datasets"
RESULTS_DIR = PART3_DIR / "results"
MODELS_DIR = PART3_DIR / "models"
PART1_RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_COLUMN = "class"
EMERGING_CLASS = 4

STANDARD_SUMMARY_FILE = (
    "task9_10_advanced_standard_summary.json"
)

EMERGING_SUMMARY_FILE = (
    "task9_10_advanced_emerging_summary.json"
)

STANDARD_MODEL_FILE = (
    "task11_advanced_standard_final_model.joblib"
)

EMERGING_MODEL_FILE = (
    "task11_advanced_emerging_final_model.joblib"
)




SCENARIO_DEFINITIONS = [

    {
        "scenario_number": 1,

        "scenario": "Scenario 1 - Concept Drift P(Y|X)",

        "model_track": "standard",

        "dataset": "new_data_selected.csv",

        "part1_analysis_script": "scenario_3_concept_drift.py",

        "part1_evidence_file": (
            "scenario_3_concept_drift_matches.csv"
        ),

        "shared_later_window_id": "standard_new_data_window",

        "independent_scenario_dataset": False,

        "interpretation": (
            "Evaluated on the common later-period window. "
            "Part 1 investigates conditional label changes "
            "among comparable records. The Task 11 score is "
            "not an isolated causal estimate of concept drift."
        )
    },

    {
        "scenario_number": 2,

        "scenario": "Scenario 2 - Covariate Shift P(X)",

        "model_track": "standard",

        "dataset": "new_data_selected.csv",

        "part1_analysis_script": "scenario_1_covariate_shift.py",

        "part1_evidence_file": (
            "scenario_1_covariate_shift_results.csv"
        ),

        "shared_later_window_id": "standard_new_data_window",

        "independent_scenario_dataset": False,

        "interpretation": (
            "Evaluated on the common later-period window. "
            "Part 1 compares historical and later feature "
            "distributions using feature-wise KS tests."
        )
    },

    {
        "scenario_number": 3,

        "scenario": "Scenario 3 - Emerging Class",

        "model_track": "emerging",

        "dataset": "emerging_new_data_selected.csv",

        "part1_analysis_script": "scenario_4_emerging_class.py",

        "part1_evidence_file": (
            "scenario_4_emerging_class_summary.csv"
        ),

        "shared_later_window_id": "emerging_new_data_window",

        "independent_scenario_dataset": True,

        "interpretation": (
            "Class 4 is excluded from historical training "
            "and validation of the emerging model, then "
            "introduced in the later evaluation. The closed-set "
            "classifier has no Class 4 output, so Class 4 recall "
            "is zero unless an unknown-class mechanism is added."
        )
    },

    {
        "scenario_number": 4,

        "scenario": "Scenario 4 - Label Distribution Shift P(Y)",

        "model_track": "standard",

        "dataset": "new_data_selected.csv",

        "part1_analysis_script": "scenario_2_label_shift.py",

        "part1_evidence_file": (
            "scenario_2_label_shift_results.csv"
        ),

        "shared_later_window_id": "standard_new_data_window",

        "independent_scenario_dataset": False,

        "interpretation": (
            "Evaluated on the common later-period window. "
            "Part 1 compares historical and later class "
            "proportions using a chi-square test."
        )
    }
]





def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required optimization summary not found: {path}\n"
            "Run task9_10_advanced_optimization.py first."
        )

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


STANDARD_SUMMARY = load_json(
    RESULTS_DIR / STANDARD_SUMMARY_FILE
)

EMERGING_SUMMARY = load_json(
    RESULTS_DIR / EMERGING_SUMMARY_FILE
)




def load_dataset(filename):

    file_path = DATA_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    if TARGET_COLUMN not in data.columns:

        raise ValueError(
            f"Target column '{TARGET_COLUMN}' "
            f"is missing from {filename}."
        )

    if data.empty:

        raise ValueError(
            f"Dataset is empty: {filename}"
        )

    X = data.drop(columns=[TARGET_COLUMN])

    y = data[TARGET_COLUMN]

    if X.columns.duplicated().any():

        raise ValueError(
            f"Duplicate feature columns found in {filename}."
        )

    if X.isna().any().any() or y.isna().any():

        raise ValueError(
            f"Missing values found in {filename}."
        )

    return X, y


def validate_split_features(
    X_train,
    X_validation,
    expected_features,
    track_name
):

    train_features = X_train.columns.tolist()

    validation_features = X_validation.columns.tolist()

    if train_features != validation_features:

        raise ValueError(
            f"{track_name}: training and validation "
            "feature columns/order differ."
        )

    if train_features != expected_features:

        raise ValueError(
            f"{track_name}: selected CSV features do not "
            "match the feature list recorded by Advanced PSO."
        )





def fit_final_model(
    track_name,
    train_file,
    validation_file,
    summary,
    model_file,
    exclude_class=None
):

    expected_features = summary.get(
        "selected_features"
    )

    best_params = summary.get(
        "best_hyperparameters"
    )

    expected_training_classes = summary.get(
        "training_classes"
    )

    if not expected_features or not isinstance(best_params, dict):

        raise ValueError(
            f"{track_name}: optimization summary is missing "
            "selected_features or best_hyperparameters."
        )

    X_train, y_train = load_dataset(train_file)

    X_validation, y_validation = load_dataset(
        validation_file
    )

    validate_split_features(
        X_train,
        X_validation,
        expected_features,
        track_name
    )



    
    if exclude_class is not None:

        if (
            exclude_class in set(y_train.unique())
            or exclude_class in set(y_validation.unique())
        ):

            raise ValueError(
                f"{track_name}: excluded class {exclude_class} "
                "appears in historical training or validation."
            )






    X_fit = pd.concat(
        [X_train, X_validation],
        ignore_index=True
    )

    y_fit = pd.concat(
        [y_train, y_validation],
        ignore_index=True
    )

    training_classes = sorted(
        y_fit.unique().tolist()
    )

    if expected_training_classes is not None:

        expected_classes = sorted(
            expected_training_classes
        )

        if training_classes != expected_classes:

            raise ValueError(
                f"{track_name}: actual training classes "
                f"{training_classes} do not match "
                f"Advanced PSO classes {expected_classes}."
            )

    if (
        exclude_class is not None
        and exclude_class in training_classes
    ):

        raise ValueError(
            f"{track_name}: class {exclude_class} "
            "leaked into final training."
        )

    model = RandomForestClassifier(
        **best_params,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_fit, y_fit)

    model_path = MODELS_DIR / model_file

    joblib.dump(model, model_path)

    print("\n" + "=" * 72)

    print(
        f"FINAL MODEL TRAINING: {track_name.upper()}"
    )

    print("=" * 72)

    print("Training dataset:", train_file)

    print("Validation dataset:", validation_file)

    print("Final fit records:", len(X_fit))

    print("Selected features:", len(expected_features))

    print("Training classes:", training_classes)

    print("Hyperparameters:", best_params)

    if exclude_class is not None:

        print("Explicitly excluded class:", exclude_class)

    print("Saved model:", model_path)

    return (
        model,
        expected_features,
        training_classes,
        len(X_fit)
    )




def evaluate_model(
    model,
    dataset_filename,
    expected_features,
    evaluation_labels,
    model_name,
    scenario,
    scenario_number,
    shared_window_id,
    independent_scenario_dataset,
    interpretation
):

    X_eval, y_true = load_dataset(
        dataset_filename
    )


    
    if X_eval.columns.tolist() != expected_features:

        raise ValueError(
            f"Feature mismatch in {dataset_filename}. "
            "The selected feature names and order must "
            "match the model's training features."
        )

    observed_labels = set(
        y_true.unique().tolist()
    )

    allowed_labels = set(
        evaluation_labels
    )

    if not observed_labels.issubset(allowed_labels):

        raise ValueError(
            f"Unexpected labels in {dataset_filename}: "
            f"{sorted(observed_labels - allowed_labels)}"
        )

    model_classes = set(
        model.classes_.tolist()
    )

    if not model_classes.issubset(allowed_labels):

        raise ValueError(
            "Model classes are inconsistent with evaluation labels."
        )


    
    y_pred = model.predict(X_eval)


    
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=evaluation_labels,
        average="macro",
        zero_division=0
    )


    
    precision, recall, class_f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=evaluation_labels,
            zero_division=0
        )
    )

    scenario_row = {

        "Scenario_Number": scenario_number,

        "Scenario": scenario,

        "Model": model_name,

        "Dataset": dataset_filename,

        "Records": int(len(y_true)),

        "Accuracy": float(accuracy),

        "Macro_F1": float(macro_f1),

        "Evaluation_Labels": ",".join(
            map(str, evaluation_labels)
        ),

        "Observed_Labels": ",".join(
            map(str, sorted(observed_labels))
        ),

        "Shared_Window_ID": shared_window_id,

        "Independent_Scenario_Dataset": bool(
            independent_scenario_dataset
        ),

        "Interpretation": interpretation
    }

    per_class_rows = []

    for label, p, r, f, count in zip(
        evaluation_labels,
        precision,
        recall,
        class_f1,
        support
    ):

        per_class_rows.append({

            "Scenario_Number": scenario_number,

            "Scenario": scenario,

            "Model": model_name,

            "Dataset": dataset_filename,

            "Class": label,

            "Precision": float(p),

            "Recall": float(r),

            "F1_Score": float(f),

            "Support": int(count),

            "Class_In_Training": bool(
                label in model_classes
            )
        })

    # Display results

    print("\n" + "-" * 72)

    print(scenario)

    print("-" * 72)

    print("Model:", model_name)

    print("Dataset:", dataset_filename)

    print("Records:", len(y_true))

    print(f"Accuracy: {accuracy:.6f}")

    print(f"Macro-F1: {macro_f1:.6f}")

    print("\nPer-Class Metrics:")

    for row in per_class_rows:

        print(
            f"Class {row['Class']}: "
            f"Precision={row['Precision']:.6f}, "
            f"Recall={row['Recall']:.6f}, "
            f"F1={row['F1_Score']:.6f}, "
            f"Support={row['Support']}, "
            f"InTraining={row['Class_In_Training']}"
        )

    return scenario_row, per_class_rows




def check_part1_evidence():

    evidence = {}

    for item in SCENARIO_DEFINITIONS:

        evidence_file = (
            PART1_RESULTS_DIR /
            item["part1_evidence_file"]
        )

        evidence[item["scenario"]] = {

            "part1_analysis_script": (
                item["part1_analysis_script"]
            ),

            "part1_evidence_file": str(
                evidence_file
            ),

            "evidence_file_exists": (
                evidence_file.exists()
            )
        }

    return evidence





def main():

    print("=" * 72)

    print(
        "TASK 11: ADVANCED PSO RANDOM FOREST - FINAL EVALUATION"
    )

    print("=" * 72)

    print(
        "Using official scenario numbering from instructor's PDF."
    )

    scenario_results = []

    per_class_results = []




  
    (
        standard_model,
        standard_features,
        standard_labels,
        standard_fit_count
    ) = fit_final_model(

        track_name="Standard six-class model",

        train_file="train_selected.csv",

        validation_file="validation_selected.csv",

        summary=STANDARD_SUMMARY,

        model_file=STANDARD_MODEL_FILE
    )



    
    (
        emerging_model,
        emerging_features,
        emerging_train_labels,
        emerging_fit_count
    ) = fit_final_model(

        track_name="Emerging-class model (class 4 excluded)",

        train_file="emerging_train_selected.csv",

        validation_file="emerging_validation_selected.csv",

        summary=EMERGING_SUMMARY,

        model_file=EMERGING_MODEL_FILE,

        exclude_class=EMERGING_CLASS
    )




    
    row, class_rows = evaluate_model(

        model=standard_model,

        dataset_filename="test_selected.csv",

        expected_features=standard_features,

        evaluation_labels=standard_labels,

        model_name="Standard Advanced-PSO Random Forest",

        scenario="Historical Test Window",

        scenario_number="Historical",

        shared_window_id="historical_test_window",

        independent_scenario_dataset=True,

        interpretation=(
            "Untouched historical test window. It was not used "
            "for feature selection, hyperparameter selection, "
            "or final model fitting."
        )
    )

    scenario_results.append(row)

    per_class_results.extend(class_rows)



   
    emerging_historical_labels = sorted(
        emerging_train_labels
    )

    row, class_rows = evaluate_model(

        model=emerging_model,

        dataset_filename="emerging_test_selected.csv",

        expected_features=emerging_features,

        evaluation_labels=emerging_historical_labels,

        model_name="Emerging Advanced-PSO Random Forest",

        scenario=(
            "Historical Test Window - Emerging Model "
            "(Known Classes)"
        ),

        scenario_number="Historical-Control",

        shared_window_id="emerging_historical_test_window",

        independent_scenario_dataset=True,

        interpretation=(
            "Additional historical control for the emerging "
            "model. The test window contains only classes "
            "known during training."
        )
    )

    scenario_results.append(row)

    per_class_results.extend(class_rows)



    
    emerging_evaluation_labels = sorted(
        set(emerging_train_labels) | {EMERGING_CLASS}
    )




   
    for scenario_info in SCENARIO_DEFINITIONS:

        if scenario_info["model_track"] == "standard":

            active_model = standard_model

            active_features = standard_features

            active_labels = standard_labels

            model_name = (
                "Standard Advanced-PSO Random Forest"
            )

        else:

            active_model = emerging_model

            active_features = emerging_features

            active_labels = emerging_evaluation_labels

            model_name = (
                "Emerging Advanced-PSO Random Forest"
            )

        row, class_rows = evaluate_model(

            model=active_model,

            dataset_filename=scenario_info["dataset"],

            expected_features=active_features,

            evaluation_labels=active_labels,

            model_name=model_name,

            scenario=scenario_info["scenario"],

            scenario_number=scenario_info["scenario_number"],

            shared_window_id=(
                scenario_info["shared_later_window_id"]
            ),

            independent_scenario_dataset=(
                scenario_info["independent_scenario_dataset"]
            ),

            interpretation=scenario_info["interpretation"]
        )

        scenario_results.append(row)

        per_class_results.extend(class_rows)




  
    scenario_df = pd.DataFrame(
        scenario_results
    )

    per_class_df = pd.DataFrame(
        per_class_results
    )

    scenario_output = (
        RESULTS_DIR /
        "task11_advanced_scenario_metrics.csv"
    )

    per_class_output = (
        RESULTS_DIR /
        "task11_advanced_per_class_metrics.csv"
    )

    scenario_df.to_csv(
        scenario_output,
        index=False
    )

    per_class_df.to_csv(
        per_class_output,
        index=False
    )




   
    metadata = {

        "task": 11,

        "classifier": "RandomForestClassifier",

        "hyperparameter_optimization": "Advanced PSO (Task 9/10)",

        "objective_function_used_in_tuning": (
            "1 - Validation Macro-F1"
        ),

        "random_state": RANDOM_STATE,

        "target_column": TARGET_COLUMN,

        "official_scenario_numbering": {

            "1": "Concept Drift P(Y|X)",

            "2": "Covariate Shift P(X)",

            "3": "Emerging Class",

            "4": "Label Distribution Shift P(Y)"
        },

        "part1_numbering_note": (
            "Part 1 script numbering differs from the instructor's "
            "official scenario numbering. The mapping is explicitly "
            "recorded per scenario."
        ),

        "data_leakage_controls": {

            "hyperparameters_selected_using": (
                "Historical validation data only"
            ),

            "final_fit_after_tuning": (
                "Historical train + historical validation"
            ),

            "historical_test_used_for_training_or_selection": False,

            "later_data_used_for_training_or_selection": False,

            "future_datasets_used_only_for_final_evaluation": True
        },

        "standard_model": {

            "optimization_summary": STANDARD_SUMMARY_FILE,

            "best_hyperparameters": (
                STANDARD_SUMMARY["best_hyperparameters"]
            ),

            "training_datasets": [
                "train_selected.csv",
                "validation_selected.csv"
            ],

            "final_fit_records": standard_fit_count,

            "training_classes": standard_labels,

            "selected_features": standard_features,

            "model_file": STANDARD_MODEL_FILE
        },

        "emerging_model": {

            "optimization_summary": EMERGING_SUMMARY_FILE,

            "best_hyperparameters": (
                EMERGING_SUMMARY["best_hyperparameters"]
            ),

            "training_datasets": [
                "emerging_train_selected.csv",
                "emerging_validation_selected.csv"
            ],

            "final_fit_records": emerging_fit_count,

            "training_classes": emerging_train_labels,

            "evaluation_classes_for_emerging_scenario": (
                emerging_evaluation_labels
            ),

            "excluded_class": EMERGING_CLASS,

            "selected_features": emerging_features,

            "model_file": EMERGING_MODEL_FILE,

            "unknown_class_detection_implemented": False
        },

        "scenario_evaluation_design": {

            "official_scenarios": SCENARIO_DEFINITIONS,

            "shared_window_explanation": (
                "Official Scenarios 1, 2 and 4 use the same "
                "later-period selected records from "
                "new_data_selected.csv. Their scores are repeated "
                "for transparent reporting, not treated as "
                "independent test estimates. Scenario 3 uses "
                "emerging_new_data_selected.csv."
            ),

            "part1_diagnostic_evidence": (
                check_part1_evidence()
            )
        },

        "output_files": [

            scenario_output.name,

            per_class_output.name,

            STANDARD_MODEL_FILE,

            EMERGING_MODEL_FILE
        ]
    }

    metadata_output = (
        RESULTS_DIR /
        "task11_advanced_run_metadata.json"
    )

    with open(
        metadata_output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )




  
   

    print("Scenario metrics:", scenario_output)

    print("Per-class metrics:", per_class_output)

    print("Run metadata:", metadata_output)

    print(
        "\nImportant: Official Scenarios 1, 2 and 4 "
        "share one later-data window."
    )

    print(
        "Their identical classification scores must not "
        "be described as independent results."
    )

    print(
        "Scenario 3 reports Class 4 separately. "
        "No unknown-class detector is implemented."
    )


if __name__ == "__main__":

    main()
