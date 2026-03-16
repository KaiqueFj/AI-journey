# 🤖 Scikit-Learn ML Challenges

A hands-on collection of Machine Learning exercises built with **scikit-learn**, completed as part of a postgraduate AI programme. This repo covers the full supervised and unsupervised ML workflow — from loading data and training models, all the way to pipelines, cross-validation, and hyperparameter tuning.

---

## 📚 Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Challenges](#challenges)
  - [Challenge 1 — Logistic Regression & Classification Report](#challenge-1--logistic-regression--classification-report)
  - [Challenge 2 — Decision Tree vs Random Forest](#challenge-2--decision-tree-vs-random-forest)
  - [Challenge 3 — Cross-Validation & Finding the Right K](#challenge-3--cross-validation--finding-the-right-k)
  - [Challenge 4 — Pipeline + GridSearchCV](#challenge-4--pipeline--gridsearchcv)
  - [Challenge 5 — End-to-End Regression Project](#challenge-5--end-to-end-regression-project)
- [Key Concepts Learned](#key-concepts-learned)
- [Results Summary](#results-summary)

---

## Overview

This project was built to practice the core scikit-learn workflow used in real ML projects:

1. Load and split data
2. Preprocess features
3. Train and evaluate models
4. Compare models using cross-validation
5. Tune hyperparameters with GridSearchCV
6. Build production-ready Pipelines

All datasets used are built into scikit-learn — no external data download required.

---

## Requirements

```bash
pip install scikit-learn numpy matplotlib
```

Python 3.8+ recommended.

---

## Challenges

### Challenge 1 — Logistic Regression & Classification Report

**Dataset:** `breast_cancer` (569 samples, 30 features, binary classification)

**Goal:** Train a Logistic Regression classifier to detect malignant vs benign tumours. Go beyond simple accuracy and understand precision, recall, and F1-score in a medical context.

**What it covers:**

- Binary classification with `LogisticRegression`
- Train/test split with `train_test_split`
- Full evaluation using `classification_report`
- Understanding why accuracy alone is misleading in healthcare (false negatives = missed cancer)

**Key result:**

```
              precision    recall  f1-score
malignant         0.97      0.91      0.94
benign            0.95      0.99      0.97
accuracy                              0.96
```

**Lesson learned:** In cancer detection, **recall** matters more than precision. Missing a real cancer case (false negative) is far more dangerous than a false alarm.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test)))
```

---

### Challenge 2 — Decision Tree vs Random Forest

**Dataset:** `digits` (1797 samples, 64 features, 10-class classification)

**Goal:** Train both a Decision Tree and a Random Forest on handwritten digit recognition. Compare their accuracy and understand why ensemble methods outperform single trees.

**What it covers:**

- Multi-class classification
- `DecisionTreeClassifier` and `RandomForestClassifier`
- Effect of `max_depth` on overfitting vs underfitting
- Understanding ensemble learning

**Key results:**

| Model                       | Accuracy |
| --------------------------- | -------- |
| Decision Tree (no limit)    | 85%      |
| Decision Tree (max_depth=5) | 66%      |
| Random Forest (no limit)    | 97%      |
| Random Forest (max_depth=5) | 93%      |

**Lesson learned:** A single Decision Tree overfits without constraints. Adding `max_depth` causes underfitting — it restricts the model too much. Random Forest averages many trees trained on random subsets, reducing overfitting and dramatically improving accuracy.

```python
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeClassifier()
forest = RandomForestClassifier()

for name, model in [('Decision Tree', tree), ('Random Forest', forest)]:
    model.fit(X_train, y_train)
    print(f'{name}: {accuracy_score(y_test, model.predict(X_test)):.2f}')
```

---

### Challenge 3 — Cross-Validation & Finding the Right K

**Dataset:** `iris` (150 samples, 4 features, 3-class classification)

**Goal:** Use 5-fold cross-validation to find the optimal number of neighbours (k) for a KNN classifier. Compare k = 1, 5, 15, 30 by mean accuracy and standard deviation.

**What it covers:**

- `cross_val_score` with `cv=5`
- Why cross-validation is more reliable than a single train/test split
- The bias-variance tradeoff observed empirically
- Interpreting mean accuracy vs standard deviation

**Key results:**

| k     | Mean Accuracy | Std       |
| ----- | ------------- | --------- |
| 1     | 0.960         | 0.025     |
| **5** | **0.973**     | **0.025** |
| 15    | 0.967         | 0.030     |
| 30    | 0.940         | 0.039     |

**Lesson learned:** k=1 overfits (memorises training points). k=30 underfits (over-smooths decision boundaries). k=5 hits the sweet spot — highest mean accuracy and lowest standard deviation. This is the **bias-variance tradeoff** in action.

```python
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X, y = load_iris(return_X_y=True)

for k in [1, 5, 15, 30]:
    scores = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=5)
    print(f'k={k:2d} → mean: {scores.mean():.3f}  std: {scores.std():.3f}')
```

---

### Challenge 4 — Pipeline + GridSearchCV

**Dataset:** `wine` (178 samples, 13 features, 3-class classification)

**Goal:** Build a proper sklearn Pipeline combining feature scaling and an SVM classifier. Use GridSearchCV to automatically find the best hyperparameters, avoiding data leakage.

**What it covers:**

- `Pipeline` to chain `StandardScaler` + `SVC`
- Why Pipelines prevent **data leakage** (fitting the scaler on test data)
- `GridSearchCV` for exhaustive hyperparameter search
- Double underscore syntax for pipeline parameters (`svc__C`, `svc__kernel`)

**Key results:**

```
Best params: {'svc__C': 1, 'svc__kernel': 'rbf'}
Best CV score: 0.972
Test accuracy:  1.000
```

**Lesson learned:** Scaling inside the pipeline ensures the scaler only sees training data during each CV fold. High C values (100, 1000) caused overfitting — C=1 found the right balance between fitting and generalising.

```python
from sklearn.datasets import load_wine
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC())])

param_grid = {
    'svc__C': [0.1, 1, 10, 100, 1000],
    'svc__kernel': ['linear', 'rbf']
}

grid = GridSearchCV(pipe, param_grid, cv=5)
grid.fit(X_train, y_train)

print('Best params:', grid.best_params_)
print(f'Test accuracy: {grid.score(X_test, y_test):.3f}')
```

---

### Challenge 5 — End-to-End Regression Project

**Dataset:** `california_housing` (20,640 samples, 8 features, regression)

**Goal:** Compare three regression models — Linear Regression, Ridge, and Random Forest — using cross-validation and RMSE. Tune the best model with GridSearchCV and evaluate on a held-out test set.

**What it covers:**

- Regression vs classification evaluation (RMSE instead of accuracy)
- `neg_root_mean_squared_error` scoring in cross-validation
- Comparing linear models vs ensemble models on a real dataset
- Full end-to-end workflow: compare → select best → tune → evaluate

**Key results:**

| Model                     | RMSE (CV) | Std       |
| ------------------------- | --------- | --------- |
| Linear Regression         | 0.721     | 0.010     |
| Ridge                     | 0.721     | 0.010     |
| Random Forest (default)   | 0.512     | 0.005     |
| **Random Forest (tuned)** | **0.509** | **0.005** |

Best hyperparameters found: `max_depth=20`, `n_estimators=200`

**Lesson learned:** Linear and Ridge performed identically — regularisation didn't help because the dataset didn't have the noise Ridge is designed to address. Random Forest outperformed both by a large margin. RMSE of 0.509 means predictions are off by ~$51k on average (prices are in $100k units), vs ~$72k for linear models — a meaningful real-world difference.

```python
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'Linear Regression': Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())]),
    'Ridge':             Pipeline([('scaler', StandardScaler()), ('model', Ridge())]),
    'Random Forest':     Pipeline([('scaler', StandardScaler()), ('model', RandomForestRegressor())])
}

for name, pipe in models.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
    print(f'{name:20s} → RMSE: {-scores.mean():.3f}  std: {scores.std():.3f}')

# Tune the best model
param_grid = {'model__n_estimators': [100, 200], 'model__max_depth': [None, 10, 20]}
grid = GridSearchCV(models['Random Forest'], param_grid, cv=5, scoring='neg_root_mean_squared_error')
grid.fit(X_train, y_train)

print(f'\nBest params: {grid.best_params_}')
print(f'Test RMSE:   {-grid.score(X_test, y_test):.3f}')
```

---

## Key Concepts Learned

| Concept                    | Description                                                                                                                    |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| **Overfitting**            | Model memorises training data, fails on new data. Fix: cross-validation, regularisation, ensemble methods.                     |
| **Underfitting**           | Model is too simple to capture patterns. Fix: increase model complexity or remove constraints.                                 |
| **Bias-Variance Tradeoff** | Low k in KNN = high variance (overfit). High k = high bias (underfit). Find the sweet spot.                                    |
| **Cross-Validation**       | Evaluates model on k different splits — far more reliable than a single train/test split.                                      |
| **Pipeline**               | Chains preprocessing + model in one object. Prevents data leakage automatically.                                               |
| **Data Leakage**           | Fitting the scaler on test data inflates performance scores. Pipelines solve this.                                             |
| **GridSearchCV**           | Exhaustively tests all hyperparameter combinations using cross-validation.                                                     |
| **RMSE**                   | Root Mean Squared Error — regression metric in the same unit as the target variable.                                           |
| **Precision vs Recall**    | Precision = correctness of positive predictions. Recall = coverage of actual positives. Context determines which matters more. |

---

## Results Summary

| Challenge | Dataset            | Best Model            | Score              |
| --------- | ------------------ | --------------------- | ------------------ |
| 1         | Breast Cancer      | Logistic Regression   | 96% accuracy       |
| 2         | Digits             | Random Forest         | 97% accuracy       |
| 3         | Iris               | KNN (k=5)             | 97.3% CV accuracy  |
| 4         | Wine               | SVC (C=1, rbf)        | 100% test accuracy |
| 5         | California Housing | Random Forest (tuned) | RMSE 0.509         |

---

## Author

Built as part of a postgraduate AI programme — practicing the scikit-learn workflow from first principles.
