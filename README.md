# Shopee Delivery Time Prediction

This repository contains a Colab-ready pipeline for predicting whether Shopee delivery orders will be on time or delayed using March 2020 operational data and regional SLA rules.

## Project Overview

- **Goal**: Build and evaluate machine learning models that estimate on-time delivery probability before dispatch, using only pre-delivery information such as pickup time and route (seller→buyer region).
- **Scope**: Covers data preparation, SLA-based label generation, exploratory data analysis (EDA), baseline logistic regression, Random Forest models, and a ready-to-use prediction function for deployment.

## Data and SLA Logic

- **Source data**: `delivery_orders_march.csv` (~3.1M rows, 6 columns) plus `SLA_matrix.xlsx` that defines 1st-attempt SLA (working days) between four regions: Metro Manila, Luzon, Visayas, and Mindanao.
- The pipeline cleans the raw file, subsamples 50k rows, converts Unix epochs to GMT+8 datetimes, infers seller/buyer regions from messy addresses, then computes an `is_ontime` label based on SLA days, excluding Sundays and selected March holidays.

## Pipeline Stages

### 1. Data Preparation

- Load SLA matrix, extract a numeric `sla_dict[(seller_region, buyer_region)] -> working_days`.
- Load and clean `delivery_orders_march.csv`, drop rows with missing `1st_deliver_attempt`, cast `orderid` to int, and create a 50k-row subsample.
- Convert `pick`, `1st_deliver_attempt`, and `2nd_deliver_attempt` from epoch seconds to timezone-aware datetimes in Asia/Singapore.
- Infer `seller_postcode_area` and `buyer_postcode_area` into four macro regions using regex on address strings, with a probabilistic fallback when parsing fails.

### 2. SLA-Based Label Creation

Implement `is_on_time(row)` to:
- Look up SLA working days for the seller–buyer region pair with a default of 5 days if missing.
- Add working days from the pickup date, skipping Sundays and defined holidays, to compute the expected last on-time delivery date.
- Label an order as on-time (`is_ontime = 1`) if the first delivery attempt occurs on/before the expected date and there is no second attempt; otherwise mark as delayed (0).
- Stratified subsampling to 10k rows is performed and saved to `train.csv` for modeling.

### 3. Exploratory Data Analysis (EDA)

- Adds diagnostic features such as `days_elapsed`, `hours_to_first`, `had_second_attempt`, plus label-encoded region IDs.
- Generates:
  - Pie chart of on-time vs delayed share (on-time ≈ 48–49%)
  - Bar plot of on-time rate per buyer region
  - Histogram of days elapsed to first attempt, split by on-time vs delayed
  - Correlation heatmap of key numerical and encoded features
- Prints cross-tabs for retries vs region and on-time rates per seller–buyer route.

### 4. Feature Engineering

- Encodes `seller_postcode_area` and `buyer_postcode_area` using both label encoding (for linear models) and one-hot encoding (for tree models).
- Derives purely pre-delivery temporal features from pickup time:
  - `pickup_hour` (0–23), `pickup_weekday` (0–6), `pickup_day` (1–31)
- Ensures that modeling uses only non-leaky features (no duration or attempt outcome fields as predictors).

### 5. Baseline Logistic Regression

- **Features**: `pickup_hour`, `pickup_weekday`, `seller_encoded`, `buyer_encoded`, and `pick` (epoch).
- **Process**:
  - Train/validation split (80/20) with stratification on `is_ontime`
  - Standard scaling of features and training of LogisticRegression
- **Performance**:
  - Validation accuracy around 0.57, AUC-ROC around 0.58
  - Coefficients suggest buyer region and pickup timing as meaningful predictors
- Includes ROC curve plotting and a synthetic test dataset generator with basic predictions written to `test_predictions.csv`.

### 6. Random Forest Modeling

- Uses one-hot encoded region features plus `pickup_hour`, `pickup_weekday`, and `pick`.
- A Pipeline with StandardScaler and RandomForestClassifier(`class_weight='balanced'`, `n_estimators=100`) fits on the same 80/20 split.
- **Evaluation**:
  - Validation accuracy ≈ 0.55, AUC-ROC ≈ 0.58, with cross-validated accuracy ≈ 0.54
  - Feature importances show the pickup epoch and time-based features dominating, followed by regional dummies
- **Outputs**:
  - Confusion matrix, feature importance bar chart, ROC curve
  - Saved artifacts: `tuned_rf_model.joblib`, `model_features.pkl`, `best_params.pkl` (placeholder hyperparameters)
  - Synthetic batch predictions saved to `rf_test_predictions.csv`

### 7. Deployment and Prediction API

- Loads the tuned Random Forest model and feature list, exposing a `predict_delay()` helper for downstream use.
- **`predict_delay(pick_epoch, seller_region, buyer_region, pickup_hour=None, pickup_weekday=None, pickup_day=None)`**:
  - Builds a single-row feature frame with numeric pickup fields and one-hot seller/buyer region columns aligned exactly to the trained feature order
  - Returns a dict with `predicted_ontime` (0/1), `on_time_proba` (0–1), and a qualitative `risk_level` ("High Delay", "Medium", or "Low Delay")
- Includes:
  - Example predictions for urban and island routes
  - Regeneration of synthetic batch data, aligned feature construction, and CSV export (`tuned_predictions.csv`)
  - A small comparison table is saved as `model_comparison.csv`, summarizing Logistic, untuned RF, and tuned RF metrics (accuracy, AUC, delayed-recall)

## File Structure
```
├── SLA_matrix.xlsx                    # Region-to-region SLA matrix
├── delivery_orders_march.csv          # Raw Shopee March 2020 logistics data
├── train.csv                          # Cleaned and labeled 10k-row training subset
├── eda_plots/                         # Saved images (EDA figure, ROC curves, etc.)
├── tuned_rf_model.joblib              # Serialized Random Forest model
├── model_features.pkl                 # Feature list for deployment
├── best_params.pkl                    # Hyperparameters
├── test_predictions.csv               # Logistic regression predictions
├── rf_test_predictions.csv            # Random Forest predictions
├── tuned_predictions.csv              # Tuned model predictions
└── model_comparison.csv               # Model performance summary
```

## How to Run

### 1. Environment Setup

- Use **Google Colab** (recommended) and install dependencies:
```bash
  pip install kaggle pandas scikit-learn matplotlib seaborn joblib
```
- Mount Google Drive and adjust dataset paths if necessary:
```python
  from google.colab import drive
  drive.mount('/content/drive')
```
- Example paths used:
  - `/content/drive/MyDrive/ShopeeData/SLA_matrix.xlsx`
  - `/content/drive/MyDrive/ShopeeData/delivery_orders_march.csv`

### 2. End-to-End Workflow

1. Run the **imports and data loading** section to read SLA and raw CSV data, then generate `train.csv`.
2. Execute the **EDA** section to create plots and basic descriptive statistics.
3. Run the **feature engineering** and **logistic regression** sections for the baseline model and diagnostics.
4. Run the **Random Forest** section to train the tuned model, inspect performance, and save model artifacts.
5. Execute the **deployment** section to load the tuned model, call `predict_delay()` for single orders, and run batch synthetic tests.

### 3. Using `predict_delay()` in Your Own Code

Once the deployment cell has run and the model artifacts exist:
```python
from your_module import predict_delay  # or ensure function cell is executed in Colab

result = predict_delay(
    pick_epoch=1583024000,          # Unix time of pickup
    seller_region='Metro Manila',   # 'Metro Manila' | 'Luzon' | 'Visayas' | 'Mindanao'
    buyer_region='Luzon'            # same region set as above
)

print(result)
# {'predicted_ontime': 0/1, 'on_time_proba': 0.xx, 'risk_level': 'High Delay'|'Medium'|'Low Delay'}
```

## Notes and Assumptions

- Holiday list and SLA values are hard-coded for March 2020 and Shopee's 1st-attempt SLA table; extending to other months requires updating these components.
- Region extraction from addresses uses heuristic regex rules with a randomized fallback, which may introduce noise but is acceptable for this modeling exercise.
- Models are designed to avoid label leakage by not including post-pickup outcomes (e.g., second attempt, realized delay) in the feature set.
