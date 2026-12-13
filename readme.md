# Lauki Finance: Credit Risk Analysis

An end-to-end machine learning project that predicts the **probability of loan default** for a customer, converts it into a **credit score (300-900)** with a rating (Poor / Average / Good / Excellent), and serves it through an interactive **Streamlit** web app.

The model is a **Logistic Regression** scorecard-style model, chosen for interpretability and for meeting the business goal of **high recall (>= 90%)** on defaulters.

---

## Table of Contents

1. [Business Problem](#business-problem)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Model Results](#model-results)
7. [Credit Score and Rating Logic](#credit-score-and-rating-logic)
8. [Requirements](#requirements)
9. [Installation and Setup](#installation-and-setup)
10. [Running the App](#running-the-app)
11. [App Inputs](#app-inputs)
12. [Known Limitations](#known-limitations)
13. [Future Improvements](#future-improvements)
14. [Author](#author)

---

## Business Problem

Lenders lose money when borrowers default. The goal is to identify risky applicants **before** a loan is sanctioned.

- **Priority metric: Recall on defaulters (target >= 90%).** Missing a real defaulter is more costly than wrongly flagging a good customer.
- **Lower precision is acceptable**, because flagged applications can go to a loan officer for manual review instead of being rejected outright.

---

## Features

**Data science pipeline**
- Merges three data sources (customer, loan and credit-bureau data) on `cust_id`
- Train/test split **before** EDA to avoid data leakage
- Data cleaning and outlier / missing-value handling
- Exploratory data analysis with KDE and distribution plots for default vs non-default groups
- Engineered features:
  - `loan_to_income` (loan amount / income)
  - `delinquent_ratio` (delinquent months x 100 / total loan months)
  - `avg_dpd_per_delinquent` (total days past due / delinquent months)
- Min-Max scaling (scaler fitted on training data only)
- Feature selection using **VIF** (multicollinearity) and **Weight of Evidence / Information Value (IV > 0.02)**
- One-hot encoding of categorical variables
- Class imbalance handling: Random Under-Sampling and **SMOTETomek**
- Models compared: Logistic Regression, Random Forest, XGBoost
- Hyperparameter tuning with **RandomizedSearchCV** and **Optuna**
- Evaluation with Classification Report, **ROC-AUC, Gini coefficient, rank-ordering (deciles) and KS statistic**
- Model, scaler and feature list saved together as a single `joblib` artifact

**Streamlit web app**
- Clean 3-column input form
- Live loan-to-income ratio calculation
- One-click **Calculate Risk** button
- Outputs: **Default Probability**, **Credit Score**, and **Rating**

---

## Project Structure

```
credit_risk_model/
|-- main.py                          # Streamlit UI
|-- prediction_helper.py             # Loads model, prepares input, predicts, scores
|-- data_preprocessing_and_eda.ipynb # Full data prep, EDA, modeling, evaluation
|-- artifactes/
|   `-- model_data.joblib            # Saved model + scaler + feature list + cols_to_scale
|-- data/
|   |-- customers.csv
|   |-- loans.csv
|   `-- bureau_data.csv
|-- requirements.txt
`-- README.md
```

| File | Purpose |
|---|---|
| `main.py` | Builds the Streamlit form, collects inputs, calls `predict()` and displays results |
| `prediction_helper.py` | Loads `model_data.joblib`, builds the model-ready row (scaling + dummy encoding), computes probability, credit score and rating |
| `data_preprocessing_and_eda.ipynb` | Everything from raw data to the trained and saved model |
| `artifactes/model_data.joblib` | Dictionary with keys `model`, `scaler`, `features`, `cols_to_scale` |

---

## Dataset

Three CSV files, 50,000 customers each, merged on `cust_id` into a single table of 33 columns:

| File | Rows x Columns | Content |
|---|---|---|
| `customers.csv` | 50,000 x 12 | Demographics: age, income, residence type, etc. |
| `loans.csv` | 50,000 x 15 | Loan amount, tenure, purpose, type, fees, etc. |
| `bureau_data.csv` | 50,000 x 8 | Open/closed accounts, delinquent months, DPD, credit utilization, enquiries |

- **Target:** `default` (1 = defaulted, 0 = repaid)
- **Class balance:** roughly 9% defaulters (imbalanced)
- **Split:** 75% train (37,500) / 25% test (12,500)

---

## Methodology

1. **Load and merge** the three datasets
2. **Train/test split** (75/25, `random_state=42`)
3. **Clean and EDA** on the training set only
4. **Feature engineering** (loan-to-income, delinquent ratio, average DPD per delinquency)
5. **Drop** columns not needed or requested by the business (dates, raw loan amount/income, raw delinquency counts)
6. **Scale** numeric columns with `MinMaxScaler`
7. **Select features**: VIF to remove multicollinear columns, then IV > 0.02 to keep predictive ones
8. **Encode** categoricals with `pd.get_dummies(drop_first=True)`
9. **Handle imbalance** with under-sampling and SMOTETomek
10. **Train and tune** Logistic Regression, Random Forest and XGBoost
11. **Evaluate** with recall, precision, AUC, Gini, deciles and KS
12. **Select final model**: Logistic Regression + SMOTETomek (interpretable, meets the recall target)
13. **Deploy** through Streamlit

**Final features used by the model**

| Type | Features |
|---|---|
| Numeric | `age`, `loan_tenure_months`, `number_of_open_accounts`, `credit_utilization_ratio`, `loan_to_income`, `delinquent_ratio`, `avg_dpd_per_delinquent` |
| Categorical (one-hot) | `residence_type`, `loan_purpose`, `loan_type` |

---

## Model Results

Results of the final Logistic Regression (SMOTETomek) on the held-out test set of 12,500 customers:

| Metric | Value |
|---|---|
| Recall (defaulters) | ~94% |
| Precision (defaulters) | ~56% |
| ROC-AUC | ~0.98 |
| Gini coefficient | ~0.97 |

> **Note:** update these numbers after re-running the final notebook (see `credit_risk_fixes.py`: corrected KS table, leak-free resampling inside a pipeline). Also add your final **KS statistic** here.

Models compared (test set, defaulter class):

| Model | Recall | Precision |
|---|---|---|
| Logistic Regression (baseline) | 0.69 | 0.84 |
| Random Forest (baseline) | 0.70 | 0.84 |
| XGBoost (baseline) | 0.73 | 0.82 |
| XGBoost + RandomizedSearch | 0.81 | 0.78 |
| XGBoost + Under-sampling | 0.98 | 0.54 |
| XGBoost + SMOTETomek | 0.84 | 0.74 |
| **Logistic Regression + SMOTETomek + Optuna (final)** | **0.94** | **0.56** |

---

## Credit Score and Rating Logic

The model's default probability is converted to a score on a 300-900 scale:

```
credit_score = 300 + (1 - default_probability) x 600
```

| Credit Score | Rating |
|---|---|
| 300 - 499 | Poor |
| 500 - 649 | Average |
| 650 - 749 | Good |
| 750 - 900 | Excellent |

---

## Requirements

**Python:** 3.10 or higher (developed on 3.13)

**For running the Streamlit app**

| Library | Purpose |
|---|---|
| `streamlit` | Web UI |
| `scikit-learn` | Logistic Regression, MinMaxScaler, metrics |
| `pandas` | Data handling |
| `numpy` | Numerical computation |
| `joblib` | Loading the saved model |

**Additionally, for running the notebook**

| Library | Purpose |
|---|---|
| `xgboost` | XGBoost model |
| `imbalanced-learn` | Under-sampling, SMOTETomek, resampling pipeline |
| `optuna` | Hyperparameter optimization |
| `statsmodels` | VIF (variance inflation factor) |
| `scipy` | Distributions for randomized search |
| `matplotlib`, `seaborn` | Visualization |
| `jupyter` / `ipykernel` | Running the notebook |

**`requirements.txt`**

```
streamlit
scikit-learn
pandas
numpy
joblib
xgboost
imbalanced-learn
optuna
statsmodels
scipy
matplotlib
seaborn
jupyter
```

> **Important:** the app must use the **same scikit-learn version** that was used to train and save `model_data.joblib`. Check with `pip show scikit-learn` and pin it (for example `scikit-learn==1.x.x`) once the project works.

---

## Installation and Setup

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd credit_risk_model

# 2. (Recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

**To retrain the model:** open `data_preprocessing_and_eda.ipynb`, place the three CSV files inside a `data/` folder, create an empty `artifactes/` folder, and run all cells. The last cell saves `artifactes/model_data.joblib`.

---

## Running the App

```bash
streamlit run main.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## App Inputs

| Input | Description | Range / Options |
|---|---|---|
| Age | Applicant age | 18 - 100 |
| Income | Annual income | >= 0 |
| Loan Amount | Requested loan amount | >= 0 |
| Loan to Income Ratio | Calculated automatically (loan / income) | Read-only |
| Loan Tenure (months) | Duration of the loan | >= 0 |
| Avg DPD | Average days past due per delinquency | >= 0 |
| Delinquency Ratio | % of loan months that were delinquent | 0 - 100 |
| Credit Utilization Ratio | % of available credit used | 0 - 100 |
| Open Loan Accounts | Number of currently open loans | 1 - 4 |
| Residence Type | Owned / Rented / Mortgage | Dropdown |
| Loan Purpose | Education / Home / Auto / Personal | Dropdown |
| Loan Type | Secured / Unsecured | Dropdown |

**Outputs:** Default Probability (%), Credit Score (300-900) and Rating.

---

## Known Limitations

- The model was trained on resampled (balanced) data, so the displayed probability can overstate real-world default risk unless it is calibrated (see the intercept correction in `credit_risk_fixes.py`).
- `prepare_df` passes dummy values for columns the scaler was fitted on but the model does not use; refitting the scaler on only the final features would make this cleaner.
- The dataset is a single snapshot; there is no time-based validation.
- The app does not yet explain *why* an applicant received a given score.

---

## Future Improvements

- Calibrate probabilities and re-tune rating cut-offs
- Show top risk drivers (feature contributions) for each prediction
- Add input validation and an "Approve / Manual Review" decision using the recall-based threshold
- Deploy on Streamlit Community Cloud
- Add model monitoring and unit tests for `prediction_helper.py`

---

## Author

**Rupesh Kumar P**
MSc Data Analytics student

GitHub: https://github.com/rupeshkumarp