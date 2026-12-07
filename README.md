<div align="center">

# Datheon Machine Learning and Data Science Internship

**Applied Machine Learning and Data Science Projects**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Active_Task-Task_1_Complete-6A1B9A?style=for-the-badge)](#completed-tasks-progress)

</div>

---

## Overview

This repository documents my practical deliverables for the **Datheon Machine Learning and Data Science Internship**, Application ID **DT 2026 CYR7R**.

Each task is organized to demonstrate reproducible data preparation, machine learning experimentation, model evaluation, and clear technical documentation.

## Task 1: Multi-Class Benchmark Classification Pipeline

The first deliverable implements an end-to-end supervised classification pipeline using the 150-sample Iris dataset.

### Dataset

The dataset contains three balanced classes:

- `setosa`
- `versicolor`
- `virginica`

Features:

- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`

### Pipeline Features

- Pandas-based data loading and validation
- Exploratory pairwise feature analysis
- 80/20 stratified train-test split
- `random_state=42` for reproducibility
- Leak-free `StandardScaler` fitting
- Logistic Regression benchmarking
- Decision Tree benchmarking
- Accuracy and classification report generation
- Confusion matrix visualization
- Decision boundary visualization

### Reproducibility

The data is divided using a stratified 80/20 split. `StandardScaler` is fitted only on `X_train`, then applied to both training and test features.

```text
Iris Dataset
      │
      ▼
80/20 Stratified Split
      │
      ├── Training Data (120 samples)
      │      ├── Fit StandardScaler
      │      ├── Train Logistic Regression
      │      └── Train Decision Tree
      │
      └── Test Data (30 samples)
             ├── Apply training-fitted scaler
             ├── Generate predictions
             └── Compare metrics and visualizations
```

---

## Technology Stack

| Category | Technology |
| :--- | :--- |
| Programming | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-Learn |
| Development Environment | Jupyter Notebook |

---

## Benchmark Results

| Model | Test Accuracy | Characteristics |
| :--- | ---: | :--- |
| Logistic Regression | 93.33% | Linear, interpretable baseline |
| Decision Tree | 96.67% | Axis-aligned, rule-based model |

Evaluation includes accuracy, macro precision, macro recall, macro F1-score, weighted F1-score, per-class metrics, and confusion matrices.

---

## Visual Outputs

### Iris Pairwise Feature Analysis

The pairplot examines feature distributions and pairwise class separation.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_pairplot.png" alt="Iris pairplot" width="85%">
</p>

### Iris Confusion Matrices

The confusion matrices compare actual and predicted Iris species for both benchmark models.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_confusion_matrix.png" alt="Iris confusion matrices" width="85%">
</p>

### Iris Decision Boundaries

The decision boundary visualization compares linear and axis-aligned model behavior.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_decision_boundary.png" alt="Iris decision boundaries" width="85%">
</p>

### Additional Model Output Screenshots

The following screenshots show additional PCA, confusion matrix, and pairplot outputs:

#### 2D PCA Decision Boundaries

<p align="center">
  <img src="assets/task_outputs/pca_decision_boundaries.png" alt="2D PCA decision boundaries" width="85%">
</p>

#### Confusion Matrices

<p align="center">
  <img src="assets/task_outputs/confusion_matrices.png" alt="Confusion matrices" width="85%">
</p>

#### Exploratory Pairplot

<p align="center">
  <img src="assets/task_outputs/pairplot.png" alt="Exploratory pairplot" width="85%">
</p>

---

## Repository Structure

```text
Datheon_Machine_Learning_And_Data_Science_Internship/
├── README.md
├── assets/
│   └── task_outputs/
│       ├── pca_decision_boundaries.png
│       ├── confusion_matrices.png
│       └── pairplot.png
└── task_01_iris_classification/
    ├── iris.csv
    ├── iris_classification_benchmark.ipynb
    └── assets/
        ├── iris_pairplot.png
        ├── iris_confusion_matrix.png
        └── iris_decision_boundary.png
```

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/joseph-akram/Datheon_Machine_Learning_And_Data_Science_Internship.git
cd Datheon_Machine_Learning_And_Data_Science_Internship
```

### 2. Create a Virtual Environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Run the Notebook

```bash
jupyter notebook
```

Open:

```text
task_01_iris_classification/iris_classification_benchmark.ipynb
```

Run all notebook cells sequentially to reproduce the pipeline and regenerate the outputs.

---

## Completed Tasks Progress

| Task | Deliverable | Status |
| :--- | :--- | :--- |
| Task 1 | Iris Multi-Class Classification Benchmark | Complete |
| Task 2 | Machine Learning Deliverable | Upcoming |
| Task 3 | Machine Learning Deliverable | Upcoming |
| Task 4 | Machine Learning Deliverable | Upcoming |

Future tasks will be documented with their own notebooks, datasets or data sources, assets, evaluation metrics, and conclusions.

---

## Learning Outcomes

- Implemented a complete supervised learning workflow.
- Applied stratified train/test splitting.
- Prevented preprocessing data leakage.
- Compared linear and tree-based classification models.
- Used metrics and visualizations for model interpretation.
- Produced a reproducible and professionally documented project.

---

## Author

**Joseph Akram**

Datheon Machine Learning and Data Science Internship
