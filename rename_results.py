
from pathlib import Path

results_path = Path(__file__).parent / "results"

rename_map = {
    "covariate_shift_results.csv": "scenario_1_covariate_shift_results.csv",
    "label_shift_results.csv": "scenario_2_label_shift_results.csv",
    "concept_drift_matches.csv": "scenario_3_concept_drift_matches.csv",
    "concept_drift_class_validation.csv": "scenario_3_class_validation.csv",
    "concept_drift_all_records.csv": "scenario_3_all_records.csv",
    "concept_drift_coverage_summary.csv": "scenario_3_coverage_summary.csv",
    "concept_drift_label_adjustment.csv": "scenario_3_label_adjustment.csv",
    "within_class_feature_analysis.csv": "scenario_3_within_class_analysis.csv",
    "conditional_drift_sensitivity.csv": "scenario_3_conditional_sensitivity.csv",
    "conditional_drift_sensitivity_periods.csv": "scenario_3_sensitivity_periods.csv",
    "conditional_drift_sensitivity_predictions.csv": "scenario_3_sensitivity_predictions.csv",
    "rolling_conditional_drift_results.csv": "scenario_3_rolling_validation_results.csv",
    "rolling_conditional_drift_predictions.csv": "scenario_3_rolling_validation_predictions.csv",
    "emerging_class_summary.csv": "scenario_4_emerging_class_summary.csv",
}

for old_name, new_name in rename_map.items():
    old_file = results_path / old_name
    new_file = results_path / new_name

    if old_file.exists():
        if new_file.exists():
            print(f"Skipped: {new_name} already exists")
        else:
            old_file.rename(new_file)
            print(f"Renamed: {old_name} -> {new_name}")
    else:
        print(f"Not found: {old_name}")

print("Finished!")
