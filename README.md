<div align="center">

# 📊 Datheon Machine Learning and Data Science Internship

**Task 1 Deliverable: Multi-Class Benchmark Classification Pipeline**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Classification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Decision Tree](https://img.shields.io/badge/Decision_Tree-96.67%25-2EA44F?style=for-the-badge)](#benchmark-results)
[![Logistic Regression](https://img.shields.io/badge/Logistic_Regression-93.33%25-0288D1?style=for-the-badge)](#benchmark-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](#license)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram/)

*A complete, leak-free machine learning classification workflow on the Iris dataset.*

[Overview](#overview) · [Task 1](#task-1-multi-class-benchmark-classification-pipeline) · [Visual Outputs](#visual-outputs) · [Benchmark](#benchmark-results) · [How to Run](#how-to-run) · [Repository Structure](#repository-structure) · [Roadmap](#completed-tasks-progress) · [License](#license)

</div>

---

## Overview

This repository documents my practical deliverables for the **Datheon Machine Learning and Data Science Internship**, Application ID **DT 2026 CYR7R**.

The repository is designed to demonstrate reproducible data preparation, exploratory analysis, supervised model training, performance evaluation, and clear technical documentation.

The active deliverable is **Task 1: Multi-Class Benchmark Classification Pipeline**, implemented using the 150-sample Iris dataset.

## Task 1: Multi-Class Benchmark Classification Pipeline

Task 1 builds an end-to-end multiclass classification workflow to distinguish three Iris species:

- `Setosa`
- `Versicolor`
- `Virginica`

### Dataset Features

| Feature | Description |
| :--- | :--- |
| `sepal_length` | Sepal length measurement |
| `sepal_width` | Sepal width measurement |
| `petal_length` | Petal length measurement |
| `petal_width` | Petal width measurement |

The dataset contains 150 observations, with 50 samples from each species.

### Pipeline Features

- Pandas-based data loading and inspection
- Exploratory pairwise feature analysis
- 80/20 stratified train-test split
- `random_state=42` for reproducibility
- Training-only `StandardScaler` fitting
- Logistic Regression benchmarking
- Decision Tree benchmarking
- Accuracy and classification reports
- Confusion matrix visualization
- Decision boundary visualization
- Exported visual assets for README documentation

### Leakage-Free Workflow

The dataset is split into 120 training observations and 30 test observations. The scaler is fitted strictly on `X_train` and the same fitted scaler is used to transform `X_test`.

```text
Iris Dataset
      │
      ▼
80/20 Stratified Split
      │
      ├── Training Data: 120 samples
      │      ├── Fit StandardScaler
      │      ├── Train Logistic Regression
      │      └── Train Decision Tree
      │
      └── Test Data: 30 samples
             ├── Transform using training-fitted scaler
             ├── Generate predictions
             └── Compare model performance
```

---

## Technology Stack

| Category | Technology |
| :--- | :--- |
| Programming Language | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-Learn |
| Development Environment | Jupyter Notebook |

---

## Visual Outputs

### Pairwise Feature Analysis

The pairplot examines feature distributions and pairwise relationships between the three Iris species.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_pairplot.png"
       alt="Iris pairplot and KDE distributions"
       width="85%">
</p>

### Confusion Matrix Comparison

The confusion matrices compare predicted and actual species for Logistic Regression and Decision Tree.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_confusion_matrix.png"
       alt="Logistic Regression and Decision Tree confusion matrices"
       width="85%">
</p>

### Decision Boundary Comparison

The decision boundary visualization compares linear and axis-aligned classification behavior.

<p align="center">
  <img src="task_01_iris_classification/assets/iris_decision_boundary.png"
       alt="Logistic Regression and Decision Tree decision boundaries"
       width="85%">
</p>

---

## Benchmark Results

| Model | Test Accuracy | Characteristics |
| :--- | ---: | :--- |
| Logistic Regression | 93.33% | Linear and highly interpretable baseline |
| Decision Tree | 96.67% | Axis-aligned rule-based model |

Both models were evaluated using the same stratified held-out test set.

### Evaluation Metrics

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrices

---

## Repository Structure

```text
Datheon_Machine_Learning_And_Data_Science_Internship/
├── LICENSE
├── README.md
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

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Open the Notebook

```bash
jupyter notebook
```

Open:

```text
task_01_iris_classification/iris_classification_benchmark.ipynb
```

Run all cells sequentially to reproduce the analysis and regenerate the visual outputs.

---

## Completed Tasks Progress

| Task | Deliverable | Status |
| :--- | :--- | :--- |
| Task 1 | Iris Multi-Class Classification Benchmark | ✅ Complete |
| Task 2 | Machine Learning Project | ⏳ Upcoming |
| Task 3 | Machine Learning Project | ⏳ Upcoming |
| Task 4 | Machine Learning Project | ⏳ Upcoming |

Future tasks will be documented with separate notebooks, datasets or data sources, assets, results, conclusions, and implementation instructions.

---

## Learning Outcomes


- Implemented a complete supervised classification workflow
- Applied stratified train-test splitting
- Prevented preprocessing data leakage
- Compared linear and tree-based models
- Used quantitative and visual evaluation techniques
- Produced a reproducible machine learning deliverable
- Documented results for technical and portfolio review

---

## Author

**Joseph Akram**

Machine Learning and Data Science Intern at Datheon

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram/)

---

## License

This project is licensed under the **MIT License**.

Copyright (c) 2026 Joseph Akram

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
