# Credit Risk Modelling – Probability of Default (PD) Estimation

## Overview

This project implements a Probability of Default (PD) model for retail credit risk using statistical and machine learning techniques. The objective is to estimate borrower default risk and quantify portfolio-level Expected Loss under a standard credit risk framework.

The modelling approach aligns with traditional Basel-style credit risk methodologies combined with modern ML techniques.

---

## Dataset

- German Credit Dataset (954 retail credit observations)
- Binary target variable: Default (1 = default, 0 = non-default)
- Default rate ≈ 30%

Features include:
- Demographics (Age, Sex)
- Financial indicators (Saving accounts, Checking account)
- Loan characteristics (Credit amount, Duration, Purpose)

---

## Methodology

### 1. Data Preprocessing
- Missing value handling for financial account fields
- One-hot encoding for categorical variables
- Standardization for numerical features
- Stratified train-test split (80-20)

### 2. Class Imbalance Handling
- Applied SMOTE to mitigate 30% default class imbalance

### 3. Models Implemented
- Logistic Regression (Basel-style interpretable model)
- Random Forest
- XGBoost

### 4. Evaluation Metrics
- ROC-AUC
- Precision, Recall, F1-score
- Confusion Matrix
- Threshold tuning analysis

---

## Results

| Model                | ROC-AUC |
|----------------------|---------|
| Logistic Regression  | ~0.76   |
| Random Forest        | ~0.77   |
| XGBoost              | ~0.77   |

- Default recall improved to 83% with threshold tuning (0.4 vs 0.5).
- Key risk drivers identified: low savings balance, weak checking account, longer loan duration.

---

## Expected Loss Estimation

Expected Loss formula:

Expected Loss = PD × LGD × EAD

Where:
- PD = Model predicted probability
- LGD assumed = 45%
- EAD = Credit amount

Portfolio-level results:
- Average Expected Loss computed per borrower
- Total projected portfolio loss ≈ ₹1.45L (test set)

---

## Key Learnings

- Importance of interpretability in regulated credit environments
- Trade-off between recall and precision in risk detection
- Practical implementation of PD modelling framework
- Portfolio-level risk quantification using Expected Loss

---

## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn

---
