# Core ML Algorithms — Telco Customer Churn

A reproducible ML pipeline that trains, tunes, and compares Logistic
Regression and Random Forest to predict customer churn, with statistical
rigor (5-fold CV, paired t-test) rather than a single accuracy number.

## Dataset & Problem

- **Dataset:** Telco Customer Churn (IBM sample, via Kaggle) — 7,043 rows, 21 columns
- **Problem type:** Binary classification
- **Target column:** `Churn` (Yes/No, encoded to 1/0)
- **Class balance:** 73.5% No / 26.5% Yes

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # macOS/Linux

pip install -r requirements.txt
```

## Running the Pipeline

```bash
python main.py
```

Loads and validates the raw CSV, builds features, trains and
5-fold-cross-validates both models, tunes Random Forest via GridSearchCV,
evaluates the tuned model on the held-out test set, and saves:
- `models/best_model.joblib`
- `results/model_comparison.csv`
- `results/confusion_matrix.png`

## Key Decisions & Justifications

- **TotalCharges missing values:** imputed with 0 — all 11 affected rows have `tenure == 0` (brand-new customers, no billing cycle completed yet), so 0 is factually correct, not a guess.
- **Categorical encoding:** one-hot (`drop_first=True`) since all categorical columns are nominal, with no natural order — label encoding would falsely imply ranking.
- **Scaling:** Logistic Regression is wrapped in a Pipeline with `StandardScaler` (magnitude-sensitive); Random Forest needs none (trees split per-feature regardless of scale).
- **Train/test split:** stratified 80/20 (`stratify=y`) — Churn is imbalanced, and an unstratified split risks too few churn cases in the test set, inflating accuracy.
- **Primary metric:** recall — missing a churner (false negative) is costlier than a false alarm.
- **Model choice:** Logistic Regression — it beat Random Forest on CV recall before and after tuning, and the gap is statistically significant.

## Results

| Model | CV Recall (mean ± std) | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.5498 ± 0.0238 | — | — | — | — |
| Random Forest (untuned) | 0.4836 ± 0.0232 | — | — | — | — |
| Random Forest (tuned) | 0.4990 (CV) | 0.6633 | 0.5267 | 0.5872 | 0.8353 |

Best Random Forest params: `{'max_depth': 20, 'min_samples_split': 5, 'n_estimators': 300}`

## Analysis Answers

1. **Best model & improvement over baseline:** Logistic Regression had the best CV recall (0.5498 ± 0.0238). Random Forest, even tuned, fell short — tuning improved it from 0.4836 to 0.4990 (+0.0154), and test recall reached 0.5267, still below baseline.
2. **Statistical significance:** Paired t-test on CV folds: **t = 7.6267, p = 0.0016**. p < 0.05, so the gap is real, not noise.
3. **Top features:** `TotalCharges` (0.186), `tenure` (0.174), `MonthlyCharges` (0.154), then `InternetService_Fiber optic` (0.049), `PaymentMethod_Electronic check` (0.045), `Contract_Two year` (0.039).
4. **Where the model fails most:** Error rate by contract — **Month-to-month: 29.75%**, One year: 12.67%, Two year: 2.68%. Month-to-month customers lack contractual lock-in, so their churn decisions are driven by more volatile, less structurally predictable factors.

## Recommendation

Use the Logistic Regression baseline over the tuned Random Forest — higher recall, statistically significant gap. Focus retention efforts on month-to-month customers, where error is highest; monitor `tenure`, `TotalCharges`, and `MonthlyCharges` as the strongest churn signals.