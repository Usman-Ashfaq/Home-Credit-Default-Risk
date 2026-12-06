# 🏦 Home Credit Risk — Default Prediction

A Data Science course project that predicts whether a loan applicant will face payment difficulties, using the Home Credit dataset.

---

## 🎯 What this project does

Financial institutions often evaluate applicants who have little or no traditional credit history. Saying "yes" to a risky borrower causes losses; saying "no" to a reliable one blocks access to credit.

This project builds a **leak-free, end-to-end binary classification pipeline** that predicts:

- `TARGET = 1` → applicant will face payment difficulties
- `TARGET = 0` → applicant will repay on time

The goal is to help lenders make fair, data-driven decisions.

---

## 📊 Dataset

| File | Rows | Columns | Role |
|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | Main training data (includes `TARGET`) |
| `application_test.csv` | 48,744 | 121 | Unlabelled test data (no `TARGET`) |
| `HomeCredit_columns_description.csv` | — | — | Official data dictionary |

> ⚠️ **Do not commit the raw CSVs to GitHub.** Add `data/` to `.gitignore` and download the files from Google Classroom (GCR) as instructed.

The data is **messy**: 64 columns have missing values, 17 have more than 60% missing, and there are sentinel values like `DAYS_EMPLOYED = 365243` and `XNA` in `CODE_GENDER`.

---

## 🧹 Project Phases

### Phase 1 — Data Cleaning
- Verified shapes match the expected table (307,511 × 122 and 48,744 × 121).
- No duplicate rows or duplicate `SK_ID_CURR`.
- Quantified missingness: 64 columns have gaps, 17 above 60%.
- Diagnosed missing types: **Structural nulls** (e.g., `OWN_CAR_AGE` missing because `FLAG_OWN_CAR = N`), **MAR** (`OCCUPATION_TYPE` missing for pensioners), and **MCAR** (random gaps in `EXT_SOURCE_1/2/3`).
- Dropped 6 columns above 60% missing (after removing 28 redundant `_MODE`/`_MEDI` housing columns at >0.95 correlation).
- Fixed anomalies: Flagged `DAYS_EMPLOYED = 365243` as `DAYS_EMPLOYED_ANOM = 1` and replaced with `NaN`; converted negative days to positive years (`AGE_YEARS`, `EMPLOYED_YEARS`); replaced `XNA` in gender with `NaN`.
- Winsorized `AMT_INCOME_TOTAL` and `AMT_CREDIT` at the 99th percentile (computed on train only) and applied `log1p` transforms.
- Added missingness indicator flags for key columns.
- **Strict anti-leakage split:** 70% train / 15% validation / 15% test, stratified on `TARGET`, done **before** any imputer, scaler, encoder, or resampler.

### Phase 2 — Exploratory Data Analysis
- **Target imbalance:** 8.07% defaults vs 91.93% repaid (11.39 : 1 ratio).
- An "always predict 0" baseline gets **91.9% accuracy but 0% recall**, proving accuracy is invalid here. We use ROC-AUC, Precision/Recall/F1, and Log-Loss/Brier.
- Generated univariate KDE/histograms, bivariate default-rate bars, and a correlation heatmap of top positive/negative correlations with `TARGET`.

### Phase 3 — Feature Engineering, Encoding & Imbalance
- **5+ engineered financial ratios:** `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_TERM`, `DAYS_EMPLOYED_RATIO`, `GOODS_CREDIT_RATIO`, `INCOME_PER_PERSON`.
- **Encoding via `ColumnTransformer`:** One-Hot Encoding for low-cardinality; Frequency/Target Encoding for high-cardinality (like `ORGANIZATION_TYPE`, fitted in-fold only); `RobustScaler`/`StandardScaler` for numerics.
- **Class imbalance:** Evaluated `class_weight='balanced'` and SMOTE (applied inside training folds only to avoid leakage).

### Phase 4 — Binary Classification Modeling
1. **Diagnostic OLS:** Fitted Linear Regression on `TARGET` to demonstrate out-of-range predictions (<0 or >1) and heteroscedastic residuals, proving why Logistic Regression is needed.
2. **Logistic Regression Suite:** Vanilla (MLE), L2 (Ridge), and L1 (Lasso) with tuned regularization.
3. **Tree Ensembles:** Depth-constrained Decision Tree, Random Forest, and a Gradient Boosting benchmark.

### Phase 5 — Evaluation & Explainability
- Evaluated on the held-out 15% test set.
- Generated the mandatory comparison table (ROC-AUC, Precision, Recall, F1 at 0.5 and tuned thresholds, Log-Loss, Brier Score).
- Plotted combined ROC and Precision-Recall curves comparing Logistic Regression vs. tree ensembles.
- Extracted and interpreted **Odds Ratios** from the winning Logistic Regression model.

### Phase 6 — Documentation
- Modular GitHub repo, pinned `requirements.txt`, and a consolidated PDF report including a **Work Distribution page**.

---

## 🏆 Leaderboard (Test Set)

| Model | ROC-AUC (CV) | ROC-AUC (Test) | F1 @ 0.5 | Log-Loss | Brier |
|---|---|---|---|---|---|
| Baseline (Always 0) | 0.500 | 0.500 | 0.000 | — | — |
| Logistic Regression (Vanilla) | | | | | |
| Logistic Regression (L2) | | | | | |
| Logistic Regression (L1) | | | | | |
| Decision Tree | | | | | |
| Random Forest | | | | | |
| Gradient Boosting | | | | | |

**Primary metric:** ROC-AUC. **Secondary:** Recall @ tuned threshold, Log-Loss, Brier Score.

---

## ▶️ How to Run

Follow these steps exactly to reproduce the project:

**1. Clone the repo:**
```bash
git clone https://github.com/<your-username>/home-credit-risk.git
cd home-credit-risk
