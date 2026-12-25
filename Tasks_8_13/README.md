# Part 3 – Hyperparameter Optimization
## Tasks 8–13

### 1. Project Overview

This folder contains the implementation of Part 3 of the OPTO team project, covering Tasks 8 to 13.

The main objective is to evaluate classification models, optimize their hyperparameters, assess their performance on historical and future data, and compare different optimization algorithms.

The implementation builds upon the preprocessing and feature-selection pipeline developed in the previous project parts.

### 2. Project Structure

```text
Tasks_8_13/
│
├── src/
│   ├── task8_model_selection.py
│   ├── task9_10_optimization.py
│   ├── task9_10_advanced_optimization.py
│   ├── task9_10_extended_optimization.py
│   ├── task11_advanced_evaluation.py
│   ├── task12_optimizer_comparison.py
│   └── task13_optimization_algorithms.py
│
├── models/
│   ├── Trained classification models
│   └── Optimized model files
│
├── results/
│   ├── CSV evaluation results
│   ├── JSON metadata and summaries
│   └── Convergence plots
│
└── README.md
```

### 3. Tasks Description

#### Task 8 – Classification Model Selection

Different classification algorithms are evaluated and compared using classification performance metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- Per-class evaluation metrics

The selected classification model is used as the basis for subsequent hyperparameter optimization tasks.

#### Task 9 – Hyperparameter Optimization

An advanced Particle Swarm Optimization (PSO) approach is used to search for suitable Random Forest hyperparameters.

The optimization process uses historical training and validation data.

#### Task 10 – Objective Function

The optimization objective is to minimize the classification error defined as:

Objective Function = 1 − Validation Macro-F1

The validation Macro-F1 score is used to evaluate candidate hyperparameter configurations.

The optimization process is performed separately for the standard and emerging-class model tracks.

#### Task 11 – Final Model Evaluation

The optimized Random Forest models are trained using the selected hyperparameters and evaluated on historical and later-period data.

The evaluation includes:

- Historical Test Window.
- Scenario 1: Concept Drift P(Y|X).
- Scenario 2: Covariate Shift P(X).
- Scenario 3: Emerging Class.
- Scenario 4: Label Distribution Shift P(Y).

Accuracy, Macro-F1, and per-class Precision, Recall, and F1-score are reported.

**Important:** Official Scenarios 1, 2, and 4 use the same later-period dataset. Their evaluation scores are therefore identical and must not be interpreted as independent experimental results.

Scenario 3 uses a separate emerging-class evaluation track in which Class 4 is excluded from historical training and validation.

The current classifier does not implement an unknown-class detection mechanism.

#### Task 12 – Optimizer Comparison

Three optimization methods are compared using Multinomial Logistic Regression:

- Gradient Descent (GD)
- Stochastic Gradient Descent (SGD)
- Newton's Method

The comparison considers classification performance, convergence, and execution time.

#### Task 13 – Optimization Algorithms Comparison

Task 13 consists of two main experiments.

**Part A: Gradient-Based Optimizers**

- Gradient Descent
- Stochastic Gradient Descent
- Newton's Method

Different learning rates, batch sizes, and damping values are evaluated where applicable.

**Part B: Metaheuristic Algorithms**

- Genetic Algorithm (GA)
- Particle Swarm Optimization (PSO)
- Simulated Annealing (SA)

The three metaheuristic algorithms are compared using a shared feature-selection objective and equal objective-evaluation budgets.

Multiple independent runs are used to assess performance and stability.

### 4. Dataset and Preprocessing

Part 3 uses the selected datasets produced by the previous project stages.

The expected dataset location is:

```text
Tasks_6_7/datasets/
```

The implementation uses the existing selected features and preprocessing pipeline to maintain consistency with the previous team work.

The expected dataset files include historical training, validation, and testing datasets, as well as later-period and emerging-class datasets.

### 5. Requirements

The following Python libraries are required:

- Python 3
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Matplotlib

### 6. How to Run

Run the scripts from the root directory of the OPTO project.

First, install the required libraries:

```bash
pip install numpy pandas scikit-learn joblib matplotlib
```

Then execute the required task:

**Task 8**
```bash
python Tasks_8_13/src/task8_model_selection.py
```

**Task 9–10**
```bash
python Tasks_8_13/src/task9_10_optimization.py
```

Advanced optimization:
```bash
python Tasks_8_13/src/task9_10_advanced_optimization.py
```

Extended optimization:
```bash
python Tasks_8_13/src/task9_10_extended_optimization.py
```

**Task 11**
```bash
python Tasks_8_13/src/task11_advanced_evaluation.py
```

**Task 12**
```bash
python Tasks_8_13/src/task12_optimizer_comparison.py
```

**Task 13**
```bash
python Tasks_8_13/src/task13_optimization_algorithms.py
```

### 7. Results and Outputs

The `results/` directory contains the generated evaluation and optimization outputs.

These include:

- Model comparison tables.
- Hyperparameter optimization summaries.
- Per-class classification metrics.
- Optimizer comparison tables.
- Convergence histories.
- Convergence visualizations.
- Feature-selection results.
- Run metadata and experimental configurations.

The `models/` directory contains saved trained and optimized model files in Joblib format.

### 8. Important Experimental Notes

1. Historical test data is kept separate from hyperparameter selection and final model fitting.
2. Later-period data is used for final evaluation rather than model optimization.
3. Standard and emerging-class model tracks are evaluated separately.
4. Class 4 is excluded from the emerging model's historical training and validation.
5. Scenarios 1, 2, and 4 share the same later-period evaluation window.
6. Scenario 3 evaluates the emerging-class setting, including the previously excluded Class 4.
7. Task 13 uses repeated runs to examine the stability of optimization algorithms.

### 9. Relationship with Previous Project Parts

Part 3 depends on the datasets and preprocessing outputs generated in the previous project stages.

The original project structure and selected-feature datasets are maintained to ensure consistency between team members' contributions.

The files in this folder represent the implementation and experimental outputs of Tasks 8–13.

---

**OPTO Team Project – Part 3: Hyperparameter Optimization**