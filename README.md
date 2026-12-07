<div align="center">

# 📊 Datheon Machine Learning and Data Science Internship

**Task 1 Deliverable: Multi Class Benchmark Classification Pipeline (Iris Dataset)**

*An end to end, leak free supervised classification pipeline on the 150 sample Iris dataset (`iris.csv`) using `StandardScaler`, an 80/20 stratified train test split, `LogisticRegression` (`93.33%` accuracy), and `DecisionTreeClassifier` (`96.67%` accuracy), with exploratory pairplots, confusion matrix heatmaps, and decision boundary visualizations.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-Classification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Decision Tree](https://img.shields.io/badge/Decision_Tree_Acc-96.67%25-2EA44F?style=for-the-badge)](#performance-and-model-benchmark)
[![Logistic Regression](https://img.shields.io/badge/Logistic_Regression_Acc-93.33%25-0288D1?style=for-the-badge)](#performance-and-model-benchmark)
[![Status](https://img.shields.io/badge/Current_Milestone-Task_1_Active-6A1B9A?style=for-the-badge)](#completed-tasks-progress)

[Overview](#-overview) · [Task 1 Pipeline](#-task-1-pipeline-and-features) · [Architecture](#-task-1-architecture) · [Visual Outputs](#-task-1-visual-outputs) · [Benchmark Results](#-performance-and-model-benchmark) · [How to Run](#-how-to-run) · [Repository Structure](#-current-repository-structure) · [Task Roadmap](#-completed-tasks-progress)

</div>

---

## 📖 Overview

This repository documents my practical deliverables for the **Datheon Machine Learning and Data Science Internship** under Application ID `DT 2026 CYR7R`[cite: 6, 25].

The active deliverable here is **Task 1: Multi Class Benchmark Classification Pipeline (Iris Dataset)**, which builds a structured and reproducible classification workflow to separate three iris species (`setosa`, `versicolor`, and `virginica`) from four morphological measurements (`sepal_length`, `sepal_width`, `petal_length`, and `petal_width`).

This task serves three primary objectives:
- **End to End Classification Engineering** covering data loading, exploratory analysis, leak free scaling, model training, and metric benchmarking on `iris.csv`.
- **Model Family Comparison** contrasting linear decision boundaries (`LogisticRegression`) against axis aligned rule splits (`DecisionTreeClassifier`) on a balanced multi class dataset.
- **Visual and Metric Diagnostics** pairing precision, recall, F1 score, and accuracy reports with pairplots, confusion matrix heatmaps, and two dimensional decision boundary plots.

---

## ✨ Task 1 Pipeline and Features

### 🧠 Core Machine Learning Workflow
- **Pandas Data Ingestion and Inspection:** Loads the 150 row, 5 column `iris.csv` dataset (`50` samples per species across `setosa`, `versicolor`, and `virginica`) and verifies zero missing values and feature distributions.
- **Exploratory Pairwise Analysis:** Generates `seaborn.pairplot` visualizations with KDE diagonals and species markers to examine class separability across sepal and petal dimensions[cite: 8, 12].
- **80/20 Stratified Split and Leak Free Scaling:** Splits the dataset 80/20 (`120` training samples and `30` test samples) with `stratify=y` (`random_state=42`) and fits `StandardScaler` strictly on `X_train` before transforming `X_test` to prevent data leakage.
- **Classifier Training and Benchmarking:** Trains both `LogisticRegression` (`max_iter=1000`) and `DecisionTreeClassifier` (`max_depth=3`) and evaluates accuracy, macro precision, macro recall, macro F1 score, and weighted F1 score alongside per class classification reports.

### 🛠️ Task 1 Components
| Component | Description |
| :--- | :--- |
| **Notebook (`task_01_iris_classification/iris_classification_benchmark.ipynb`)** | Complete pipeline covering data loading, EDA, `StandardScaler`, 80/20 split, model training, classification reports, confusion matrices, and decision boundaries[cite: 8, 25]. |
| **Starter Dataset (`task_01_iris_classification/iris.csv`)** | 150 records across `setosa`, `versicolor`, and `virginica` with `sepal_length`, `sepal_width`, `petal_length`, and `petal_width`[cite: 8, 25]. |
| **Visual Assets (`task_01_iris_classification/assets/`)** | Exported output plots for pairplot distributions, side by side confusion matrix heatmaps, and decision boundaries over standardized petal features[cite: 8, 18, 19, 20, 25]. |

---

## 🏗️ Task 1 Architecture

```text
┌─────────────────────────┐     ┌──────────────────────────────┐     ┌────────────────────────────────┐
│  iris.csv Dataset       │ ──▶ │  80/20 Stratified Split &    │ ──▶ │  Model Training & Evaluation   │
│  (150 Rows, 3 Species)  │     │  StandardScaler (Train Only) │     │  LogisticRegression & Tree     │
└─────────────────────────┘     └──────────────────────────────┘     └───────────────┬────────────────┘
                                                                                     │
┌─────────────────────────┐     ┌──────────────────────────────┐                     ▼
│  Decision Boundaries &  │ ◀── │  Confusion Matrix Heatmaps & │ ◀── ┌────────────────────────────────┐
│  Species Predictions    │     │  Classification Reports      │     │  Accuracy, Precision, Recall,  │
└─────────────────────────┘     └──────────────────────────────┘     │  and F1 Score Benchmarks       │
                                                                     └────────────────────────────────┘
