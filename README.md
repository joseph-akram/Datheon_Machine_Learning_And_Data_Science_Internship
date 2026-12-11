<div align="center">

# 📊 Datheon Machine Learning and Data Science Internship

**Complete Deliverables: End-to-End ML & NLP Pipelines**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Models-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Manipulation-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](#license)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram/)

*A comprehensive portfolio demonstrating data preparation, exploratory analysis, supervised model training, performance evaluation, and deployment-ready pipelines.*

[Overview](#overview) · [Task 1](#task-1-multi-class-benchmark-classification-pipeline) · [Task 2](#task-2-california-housing-regression-pipeline) · [Task 3](#task-3-customer-churn-classification-benchmark) · [Task 4](#task-4-nlp-sentiment-classification) · [How to Run](#how-to-run) · [License](#license)

</div>

---

## Overview

This repository documents my practical deliverables for the **Datheon Machine Learning and Data Science Internship**, Application ID **DT 2026 CYR7R**.

The repository demonstrates reproducible data preparation, exploratory analysis, supervised model training, performance evaluation, and clear technical documentation across four distinct domains: Multi-Class Classification, Regression, Imbalanced Classification, and Natural Language Processing.

---

## Task 1: Multi-Class Benchmark Classification Pipeline

Task 1 builds an end-to-end multiclass classification workflow to distinguish three Iris species: `Setosa`, `Versicolor`, and `Virginica`.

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
- 80/20 stratified train-test split (`random_state=42`)
- Training-only `StandardScaler` fitting (Leakage-Free)
- Logistic Regression and Decision Tree benchmarking
- Accuracy, classification reports, and confusion matrices
- Exported visual assets for documentation

### Visual Outputs

**Pairwise Feature Analysis**
<p align="center">
  <img src="task_01_iris_classification/assets/iris_pairplot.png" alt="Iris pairplot" width="85%">
</p>

**Confusion Matrix & Decision Boundary Comparison**
<p align="center">
  <img src="task_01_iris_classification/assets/iris_confusion_matrix.png" alt="Confusion Matrices" width="85%">
  <br>
  <img src="task_01_iris_classification/assets/iris_decision_boundary.png" alt="Decision Boundaries" width="85%">
</p>

### Benchmark Results

| Model | Test Accuracy | Characteristics |
| :--- | ---: | :--- |
| Logistic Regression | 93.33% | Linear and highly interpretable baseline |
| Decision Tree | 96.67% | Axis-aligned rule-based model |

---

## Task 2: California Housing Regression Pipeline

Task 2 focuses on predictive modeling and comprehensive error analysis for real estate data. The goal is to predict the median house value based on various socio-economic and geographic features.

### Pipeline Features
- **Feature Engineering:** Created interaction terms (e.g., `lat_lon_interaction`), logarithmic transformations (`log_population`), and ratio-based features.
- **Model Benchmarking:** Compared Ordinary Least Squares (OLS) against regularized models: Ridge (L2) and Lasso (L1).
- **Hyperparameter Tuning:** Conducted extensive Alpha tuning via cross-validation to prevent overfitting.
- **Error Analysis:** Evaluated models using R², RMSE, MAE, and deep residual analysis.

### Visual Outputs

**Exploratory Data Analysis & Spatial Distribution**
<p align="center">
  <img src="task_02_real_estate_regression/assets/01_eda_target_ocean_spatial_overview.png.jpeg" alt="Housing EDA" width="95%">
  <br>
  <img src="task_02_real_estate_regression/assets/02_correlation_matrix_features_engineered.png.jpeg" alt="Correlation Matrix" width="95%">
</p>

**Alpha Tuning & Feature Coefficients**
<p align="center">
  <img src="task_02_real_estate_regression/assets/03_regularization_alpha_tuning_curves.png.jpeg" alt="Alpha Tuning" width="95%">
  <br>
  <img src="task_02_real_estate_regression/assets/04_standardized_feature_coefficients_comparison.png.jpeg" alt="Feature Coefficients" width="95%">
</p>

**Model Predictions & Residual Error Curves**
<p align="center">
  <img src="task_02_real_estate_regression/assets/05_test_predicted_vs_actual_and_residuals.png.jpeg" alt="Predicted vs Actual" width="95%">
  <br>
  <img src="task_02_real_estate_regression/assets/06_residuals_vs_fitted_diagnostic.png.jpeg" alt="Residuals vs Fitted" width="95%">
</p>
```[cite: 1, 2, 3, 4, 5, 6]

### Benchmark Results
- **OLS:** R² = 0.6621 | RMSE = $66,538
- **Ridge (L2):** R² = 0.6621 | RMSE = $66,539
- **Lasso (L1):** R² = 0.6619 | RMSE = $66,566

*Note: Regularization did not significantly improve RMSE over OLS, but Lasso provided excellent feature selection capabilities.*

---

## Task 3: Customer Churn Classification Benchmark

Task 3 addresses a critical business problem: predicting customer churn. The dataset exhibits a significant class imbalance (73.5% No Churn vs. 26.5% Churn).

### Pipeline Features
- **Imbalance Handling:** Utilized `class_weight='balanced'` across all models to penalize majority class overfitting.
- **Advanced Ensembles:** Benchmarked RandomForest, ExtraTrees, and HistGradientBoosting.
- **Evaluation Metrics:** Focused on ROC-AUC, Precision/Recall, and F1-Score rather than raw accuracy.
- **Feature Importance:** Extracted Gini importance to identify key churn drivers (e.g., Tenure, Contract Type).

### Visual Outputs

**EDA & Class Imbalance Overview**
<p align="center">
  <img src="task_03_churn_classification_benchmark/output_figures/fig1_metric_viz.png" alt="Churn EDA" width="95%">
</p>

**ROC-AUC Curves & Confusion Matrix Diagnostics**
<p align="center">
  <img src="task_03_churn_classification_benchmark/output_figures/fig2_model_result.png" alt="ROC-AUC Curves" width="95%">
</p>

**Top 10 Most Influential Features**
<p align="center">
  <img src="task_03_churn_classification_benchmark/output_figures/fig3_eval_summary.png" alt="Feature Importance" width="90%">
</p>

### Benchmark Results
- **RandomForest (balanced):** AUC = 0.8414
- **ExtraTrees (balanced):** AUC = 0.8311
- **HistGradientBoosting (balanced):** AUC = 0.8319

*The Random Forest model achieved the highest ROC-AUC score, successfully identifying churners while handling the imbalanced dataset.*

---

## Task 4: NLP Sentiment Classification

Task 4 implements an end-to-end Natural Language Processing (NLP) pipeline to classify customer reviews (Positive, Negative, Neutral) using TF-IDF vectorization and Scikit-Learn classifiers.

### Pipeline Features
- **Advanced Text Preprocessing:** Regex-based HTML/URL removal, negation-aware stopword filtering (preserving words like "not", "never"), and WordNet lemmatization.
- **TF-IDF Vectorization:** Extracted features using `max_features=5000`, `ngram_range=(1, 2)` for bigrams, and `sublinear_tf=True`.
- **Leakage-Free CV:** Implemented Pipeline inside Cross-Validation.
- **Class Handling:** The `neutral` class contained only 1 sample, thus the modeling focused strictly on the binary (Positive/Negative) subset to prevent model distortion.
- **Models:** Benchmarked Multinomial Naive Bayes vs. Logistic Regression.

### Visual Outputs

**EDA: Class Distribution & Review Lengths**
<p align="center">
  <img src="task_04_nlp_sentiment_classification/output_figures/fig1_eda_distribution.png" alt="NLP EDA" width="95%">
</p>

**Model Comparison & Confusion Matrices**
<p align="center">
  <img src="task_04_nlp_sentiment_classification/output_figures/fig2_model_comparison.png" alt="NLP Models" width="95%">
</p>

### Benchmark Results (Binary Subset)
- **MultinomialNB:** 3-Fold CV Accuracy = 0.44
- **LogisticRegression:** 3-Fold CV Accuracy = 0.44 
*(Note: Metrics are illustrative due to the extremely small sample size of the test split).*

---

## Repository Structure

```text
Datheon_Machine_Learning_And_Data_Science_Internship/
├── LICENSE
├── README.md
├── task_01_iris_classification/
│   ├── iris.csv
│   ├── iris_classification_benchmark.ipynb
│   └── assets/
├── task_02_real_estate_regression/
│   ├── california_housing.csv
│   ├── real_estate_regression_pipeline.ipynb
│   └── assets/
├── task_03_churn_classification_benchmark/
│   ├── telco_churn.csv
│   ├── churn_classification_benchmark.ipynb
│   └── assets/
└── task_04_nlp_sentiment_classification/
    ├── sentiment_reviews.csv
    ├── nlp_sentiment_classification_tfidf.ipynb
    └── assets/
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
| Task 1 | Iris Multi Class Classification Benchmark | ✅ Complete |
| Task 2 | California Housing Regression Pipeline | ✅ Complete |
| Task 3 | Customer Churn Classification Benchmark | ✅ Complete |
| Task 4 | NLP Sentiment Classification | ✅ Complete |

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
