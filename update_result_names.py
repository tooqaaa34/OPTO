
from pathlib import Path

project_path = Path(__file__).parent
src_path = project_path / "src"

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

for file in src_path.glob("*.py"):
    content = file.read_text(encoding="utf-8")
    updated = content

    for old_name, new_name in rename_map.items():
        updated = updated.replace(old_name, new_name)

    if updated != content:
        file.write_text(updated, encoding="utf-8")
        print(f"Updated: {file.name}")

print("Finished updating result filenames!")
