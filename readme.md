# Spotter Freight Rate Prediction Challenge

End-to-end machine learning solution for predicting truckload freight `posted_rate` across the 12,000-load November–December 2025 validation dataset and the 31-day fixed-lane December 2025 benchmark.

---

## Project Structure

```text
Spotter/
├── src/
│   ├── __init__.py
│   ├── config.py          # Centralized paths and schema constants
│   ├── eda.py             # Exploratory data analysis & data-quality audit
│   ├── cleaning.py        # Leakage-free DataCleaner, outlier filtering & December coordinate lookup
│   ├── features.py        # 45-feature full schema & 42-feature December schema builders
│   ├── train.py           # Expanding-window temporal CV & 2-month holdout benchmarking
│   ├── predict.py         # Model training, artifact persistence & inference CSV generation
│   └── report.py          # Automated PDF technical report generator
├── outputs/
│   ├── eda/               # EDA summary JSON & diagnostic plots
│   ├── metrics/           # CV fold metrics, model comparison tables & diagnostic charts
│   └── models/             # Generated locally; model artifacts are not uploaded
├── scorer_results/
│   └── candidate_december.png
├── train-test.csv                       # Original labeled development data (48,000 rows, Jan–Oct 2025)
├── validation.csv                       # Original holdout features (12,000 rows, Nov–Dec 2025)
├── validation-predictions-template.csv  # Original submission ID template (12,000 rows)
├── december-chart-inputs.csv            # Original 31-day fixed-lane December inputs
├── score.py                             # Official Spotter validation & chart script
├── validation_predictions.csv           # Generated 12,000 validation predictions
├── december_predictions.csv             # Generated 31 fixed-lane December predictions
├── Spotter_Freight_Rate_Assessment_Report.pdf  # Final PDF technical report
├── requirements.txt
├── .gitignore
└── readme.md
```

---

## Setup & Installation

Python **3.12** is recommended for prebuilt wheel compatibility across `catboost`, `lightgbm`, `xgboost`, and `scikit-learn`.

### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux / macOS
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Execution Workflow

Run all commands from the project root directory (`Spotter/`):

1. **Exploratory Data Analysis & Data Quality Audit**
   ```bash
   python -m src.eda
   ```
   Generates `outputs/eda/eda_summary.json`, `daily_trends.png`, `rate_distributions.png`, and `data_quality_checks.png`.

2. **Temporal Validation & Model Benchmarking**
   - Full-feature 6-model expanding temporal CV (`2025-06`–`2025-10`) and 2-month holdout (`2025-09`–`2025-10`):
     ```bash
     python -m src.train --mode full
     ```
   - December-schema CatBoost expanding temporal CV (42 features strictly derivable from `december-chart-inputs.csv` + static training city coordinates; no `validation.csv` or `market_index`):
     ```bash
     python -m src.train --mode december
     ```

3. **Train Final Models, Persist Artifacts & Generate Predictions**
   ```bash
   python -m src.predict
   ```
   Saves `catboost_full_model.cbm`, `catboost_december_model.cbm`, `data_cleaner.joblib`, and metadata to `outputs/models/`, and writes `validation_predictions.csv` (12,000 rows) and `december_predictions.csv` (31 rows). To reuse saved models without retraining:
   ```bash
   python -m src.predict --skip-train
   ```

4. **Run Official Scorer**
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
   ```
   Validates schema, row counts, `load_id` alignment, fixed December constraints, and positive rates, and generates `scorer_results/candidate_december.png`.

5. **Generate PDF Technical Report**
   ```bash
   python -m src.report
   ```
   Outputs `Spotter_Freight_Rate_Assessment_Report.pdf`.

---

## Methodology & Verified Results Summary

- **Key Data-Quality Fixes:**
  - Recovered sign-flipped negative `weight` values via `abs(weight)` + indicator flags (`292` train rows, `145` validation rows).
  - Imputed missing `weight` with training-fit equipment medians and missing `market_index` with same-date/training medians.
  - Filtered disjoint training target anomalies (`rate_per_mile < 1.3` or `> 3.8`, ~1.41% of rows) inside training folds only.
  - Dropped `quote_signal` after discovering monthly sign-flipping regimes (`+0.996` / `-0.994`) that collapse to uncorrelated noise in Aug, Nov, and Dec.
- **Validation Performance (`rate_per_mile * distance` formulation):**
  - **CatBoost (45 full features):** 5-fold Expanding CV Clean MAE **\$55.11**, RMSE **\$80.00**, $R^2$ **0.9964** | 2-Month Holdout (`Sep–Oct`) Clean MAE **\$66.02**, RMSE **\$91.76** (outperforming Ensemble \$58.29, XGBoost \$60.40, LightGBM \$60.83, HistGB \$60.93, and Ridge \$95.88 on CV).
  - **CatBoost_December_Schema (42 features, no `market_index`):** 5-fold Expanding CV Clean MAE **\$58.90**, RMSE **\$84.23**, $R^2$ **0.9957** | 2-Month Holdout (`Sep–Oct`) Clean MAE **\$42.06**, RMSE **\$61.30**.
