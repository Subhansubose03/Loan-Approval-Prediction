# 🏦 Loan Approval Prediction — EDA & Machine Learning

An end-to-end analysis of loan applications: data cleaning, 15 exploratory questions answered with statistical tests and visualizations, a comparison of three classification models, and predictions for a set of unseen applicants.

**Tech stack:** Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn · Google Colab

---

## 📌 Project Overview

Lenders must decide quickly whether to approve a loan. This project explores which applicant characteristics (credit history, income, education, property area and more) are linked to approval, then builds models to predict the decision for new applicants.

**Objectives**
- Clean and validate the loan application data
- Answer 15 analytical questions using charts and statistical tests (chi-square, Mann-Whitney U)
- Engineer debt-burden features (total income, loan-to-income ratio, EMI)
- Compare Logistic Regression, Random Forest and Gradient Boosting using cross-validation
- Predict the loan status of 367 unseen applicants

---

## 📂 Dataset

| File | Rows | Columns | Description |
|---|---|---|---|
| `train.csv` | 614 | 13 | Labelled applications, includes `Loan_Status` |
| `test_1.csv` | 367 | 12 | Unlabelled applications to predict |

| Column | Description |
|---|---|
| `Loan_ID` | Unique application ID |
| `Gender` | Male / Female |
| `Married` | Marital status |
| `Dependents` | Number of dependents (0, 1, 2, 3+) |
| `Education` | Graduate / Not Graduate |
| `Self_Employed` | Self-employment status |
| `ApplicantIncome` | Applicant income |
| `CoapplicantIncome` | Coapplicant income |
| `LoanAmount` | Loan amount (in thousands) |
| `Loan_Amount_Term` | Loan term in months |
| `Credit_History` | 1 = meets credit guidelines, 0 = does not |
| `Property_Area` | Urban / Semiurban / Rural |
| `Loan_Status` | Target: Y = approved, N = rejected (train only) |

---

## 🧹 Data Cleaning & Feature Engineering

1. **Checked data quality:** no duplicate rows or duplicate Loan_IDs in the training data
2. **Handled missing values** (train): Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3
   - EDA: categorical gaps filled with the mode, numeric gaps with the median; missing credit history kept as its own group to study it
   - Modelling: imputation fitted **inside the pipeline** on training folds only, to prevent data leakage
3. **Engineered features:** `TotalIncome`, `LoanToIncome`, `EMI`, and a `Credit_Missing` indicator
4. **Handled skewed values:** log transform of income and loan amount for modelling

---

## 🔍 Key Findings

| # | Question | Finding |
|---|---|---|
| 1 | Overall approval rate | 68.7% approved (422) vs 31.3% rejected (192) |
| 2 | Credit history | Good history approved 79.6% vs bad history 7.9% (p < 0.001), the strongest factor |
| 3 | Gender | Female 67.0% vs male 69.1%, not significant (p = 0.739) |
| 4 | Marital status | Married 71.8% vs unmarried 62.9%, significant (p = 0.030) but modest |
| 5 | Education | Graduate 70.8% vs non-graduate 61.2%, significant (p = 0.043) but modest |
| 6 | Dependents | No clear pattern (64.7% to 75.2% across groups) |
| 7 | Self-employment | 68.3% vs 68.8%, no meaningful difference |
| 8 | Property area | Semiurban 76.8%, Urban 65.8%, Rural 61.5% (p = 0.002) |
| 9 | Applicant income | Median about 3,800 for both groups, no significant difference (p = 0.918) |
| 10 | Coapplicant | With coapplicant 71.8% vs without 64.8% |
| 11 | Loan amount | Median 128 for both groups, no significant difference (p = 0.398) |
| 12 | Loan term | 360 months dominates (526 of 614 loans); other terms have too few records |
| 13 | Loan-to-income ratio | Similar medians for both groups (p = 0.551) |
| 14 | Correlations | Credit history is the only variable clearly related to approval (r = 0.56) |
| 15 | Missing credit history | 74.0% approved, close to the good-history group |

---

## 📊 Visualizations

### 1. Overall approval rate
![Approval distribution](images/q01_approval_distribution.png)

### 2. Credit history vs approval
![Credit history](images/q02_credit_history.png)

### 3. Gender vs approval
![Gender](images/q03_gender.png)

### 4. Marital status vs approval
![Marital status](images/q04_marital_status.png)

### 5. Education vs approval
![Education](images/q05_education.png)

### 6. Dependents vs approval
![Dependents](images/q06_dependents.png)

### 7. Self-employment vs approval
![Self-employed](images/q07_self_employed.png)

### 8. Property area vs approval
![Property area](images/q08_property_area.png)

### 9. Applicant income
![Applicant income](images/q09_applicant_income.png)

### 10. Coapplicant presence
![Coapplicant](images/q10_coapplicant.png)

### 11. Loan amount
![Loan amount](images/q11_loan_amount.png)

### 12. Loan term
![Loan term](images/q12_loan_term.png)

### 13. Loan-to-income ratio
![Loan to income](images/q13_loan_to_income.png)

### 14. Correlation heatmap
![Correlation heatmap](images/q14_correlation_heatmap.png)

### 15. Missing credit history

Applicants with no credit history recorded (50 records) were approved 74.0% of the time, similar to the good-history group (79.6%) and very different from bad history (7.9%). They should not be treated as bad credit.

---

## 🤖 Machine Learning

- **Split:** stratified 80/20 (491 train / 123 validation), `random_state=42`
- **Validation:** 5-fold stratified cross-validation on the training portion
- **Pipeline:** median/mode imputation, scaling and one-hot encoding fitted inside the pipeline
- **Class imbalance:** balanced class weights for Logistic Regression and Random Forest

| Model | CV Accuracy | CV F1 | CV ROC-AUC | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.715 | 0.793 | 0.723 | 0.837 | 0.901 | 0.859 | 0.880 | 0.872 |
| Random Forest | 0.751 | 0.825 | 0.767 | 0.854 | 0.914 | 0.871 | 0.892 | 0.863 |
| Gradient Boosting | **0.788** | **0.861** | 0.728 | **0.870** | 0.871 | **0.953** | **0.910** | 0.850 |

![Model comparison](images/model_comparison.png)

![ROC curves](images/roc_curves.png)

![Confusion matrix](images/confusion_matrix.png)

![Feature importance](images/feature_importance.png)

**Takeaways**
- Gradient Boosting performed best on F1 and recall; Random Forest had the best cross-validated ROC-AUC.
- Validation scores are higher than cross-validated scores, and the validation set has only 123 rows, so **cross-validated results are the more realistic estimate** (about 79% accuracy).
- The model finds approvals well (recall 0.95) but misses about a third of rejections (recall 0.68).
- Credit history is the most important feature (importance 0.233), well ahead of loan-to-income ratio (0.112) and applicant income (0.105).

### Test predictions

Using the best model retrained on all labelled data, the 367 applicants in `test_1.csv` were predicted as **290 approved and 77 rejected**. Results are saved in `loan_predictions.csv`. The test file has no true labels, so these predictions cannot be scored here.

---

## ⚠️ Limitations

- Small dataset (614 labelled records), so results can vary between splits
- Learning dataset only, not a validated credit-risk model, and **must not be used for real lending decisions**
- Statistical differences for marital status and education are modest and may be explained by other factors, so they are not evidence of cause

---

## 🚀 How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/Subhansubose03/Loan-Approval-Prediction.git
   cd Loan-Approval-Prediction
   ```
2. Install dependencies
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
   ```
3. Keep `train.csv` and `test_1.csv` in the same folder as the notebook
4. Open and run `Loan_Approval_EDA_and_Prediction.ipynb`

**On Google Colab:** upload the notebook, then upload `train.csv` and `test_1.csv` using the folder icon in the left sidebar before running all cells.

---

## 📁 Repository Structure

```
├── Loan_Approval_EDA_and_Prediction.ipynb   # Full analysis notebook
├── train.csv                                # Labelled data
├── test_1.csv                               # Unlabelled data
├── loan_predictions.csv                     # Model predictions for test_1.csv
├── images/                                  # Charts used in this README
└── README.md
```

---

## 👤 Author

**Subhansu Bose**
Data Analyst | Python · SQL · Power BI · Excel

- 💼 LinkedIn: [subhansu-bose](https://www.linkedin.com/in/subhansu-bose-576872246/)
- 🐙 GitHub: [Subhansubose03](https://github.com/Subhansubose03)
