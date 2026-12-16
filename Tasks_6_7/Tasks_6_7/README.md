# Tasks 6–7: Genetic Algorithm Feature Selection

Source: supplied Part 1 gas sensor dataset. Original files are unchanged.

## Method
A binary chromosome contains 128 bits. Each nonempty candidate is evaluated by fitting a DecisionTreeClassifier (max_depth=10, min_samples_leaf=3, random_state=42) on historical training records and computing macro-F1 on the separate historical validation set. Fitness = macro-F1 - 0.08 * selected_count / 128. Population 10, seven generations, tournament size 3, two elites, uniform crossover probability 0.9, independent bit mutation probability 1/128, seed 42. Initial inclusion probabilities range from 0.05 to 0.4. Duplicate masks are cached. The classifier is a fast wrapper choice, not the final optimized classifier for Task 9.

## Results and justification

### Standard six-class experiment
Selected 23 of 128 features (82.03% reduction). Validation macro-F1: 0.981241; all-feature comparator: 0.961239; fitness: 0.966866; distinct evaluated masks including comparator: 48.
Selected features: Feature7, Feature11, Feature13, Feature14, Feature15, Feature23, Feature26, Feature27, Feature36, Feature38, Feature40, Feature41, Feature49, Feature78, Feature81, Feature83, Feature96, Feature106, Feature108, Feature116, Feature121, Feature123, Feature124.
The subset is justified by its observed validation fitness and improved validation macro-F1 compared with the same classifier on all features. Individual selected features are not necessarily independently important; tree importances are supplementary and not SHAP values.
Rows: {'train': 4153, 'validation': 890, 'test': 890, 'new_data': 7977}

### Emerging class (class 4 excluded from historical splits)
Selected 23 of 128 features (82.03% reduction). Validation macro-F1: 0.982901; all-feature comparator: 0.972313; fitness: 0.968526; distinct evaluated masks including comparator: 47.
Selected features: Feature7, Feature11, Feature13, Feature14, Feature15, Feature17, Feature23, Feature26, Feature27, Feature34, Feature36, Feature38, Feature41, Feature78, Feature81, Feature83, Feature93, Feature96, Feature106, Feature107, Feature108, Feature116, Feature123.
The subset is justified by its observed validation fitness and improved validation macro-F1 compared with the same classifier on all features. Individual selected features are not necessarily independently important; tree importances are supplementary and not SHAP values.
Rows: {'train': 3814, 'validation': 818, 'test': 817, 'new_data': 7977}

## Task 7 outputs and checks
All eight selected CSVs were verified against the source labels, row counts, feature order and training-fitted scaling. Standard new_data_selected.csv serves the three natural shift analyses, which share the same later records in Part 1. Emerging-class selection uses a separate scaler and GA, excludes class 4 from historical train/validation/test, and retains all later labels. No final test or future records were used to choose the mask.

## Limitations
The search budget and seed are fixed; this is the best observed subset, not a proven global optimum. Validation scores are used for selection and are not independent test estimates. The original historical split is retained. No final test scores, hyperparameter optimization, or SHAP are claimed.

## Reproduce
Install requirements, then run from this folder:
```bash
python src/ga.py --source "/path/to/original/datasets"
```
Use datasets/ and results/summary.json for Tasks 8–13. The saved GA classifier is only a feature-selection wrapper.
