# Hotel Booking Demand ML Project

This repository contains the data understanding, cleaning, and EDA pipeline for the Hotel Booking Demand dataset to predict `is_canceled`.

## Project Structure
- `data/raw/hotel_bookings.csv`: Original raw dataset.
- `data/processed/hotel_bookings_cleaned.csv`: Cleaned dataset, ready for modeling.
- `notebooks/01_data_understanding_cleaning_eda.ipynb`: Jupyter notebook containing the full pipeline.
- `README.md`: This file.

## Cleaning Summary
- **Data Deduplication:** Removed exact duplicate rows.
- **Missing Values:**
  - `company`: Dropped (>94% missing).
  - `agent`: Filled with `0`.
  - `children`: Filled with `0`.
  - `country`: Filled with `'Unknown'`.
- **Anomalies Fixed:**
  - Removed bookings with 0 guests (`adults + children + babies == 0`).
  - Removed extreme ADR outliers (`adr == 5400`).
  - Standardized "Undefined" values in categorical columns.
- **Data Types:** Converted `children` and `agent` columns to integer.
- **Leakage Prevention:** Removed `reservation_status` and `reservation_status_date` to prevent target leakage, as these reflect the outcome of the reservation.

**Rows Before:** 119,390
**Rows After:** ~118,000+ (precise count in notebook)

## Top EDA Insights
1. **Deposit Type:** The strongest predictor of cancellation; `Non Refund` deposits have extremely high cancellation rates.
2. **Lead Time:** Bookings made with long lead times are more likely to be cancelled.
3. **Market Segment:** Groups and OTAs show higher cancellation propensity.
4. **Historical Behavior:** Previous cancellations are a strong indicator of future cancellations.


## Machine Learning Modeling @muhabosama41

Three machine learning models were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### Model Comparison

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 0.7705 | 0.8423 | 0.8159 |
| Precision | 0.5552 | 0.6963 | 0.6176 |
| Recall | 0.8025 | 0.7494 | 0.8560 |
| F1-Score | 0.6563 | 0.7219 | 0.7175 |
| ROC-AUC | 0.8590 | 0.9040 | 0.9113 |

### XGBoost Hyperparameter Tuning

RandomizedSearchCV was used with 3-fold Stratified Cross-Validation.

Best Cross-Validation ROC-AUC: 0.91318

Best Parameters:

- n_estimators: 500
- max_depth: 6
- learning_rate: 0.05
- subsample: 0.8
- colsample_bytree: 0.7
- min_child_weight: 3
- gamma: 0.3
- reg_lambda: 1

### Optimized XGBoost Results

| Metric | Score |
|---|---:|
| Accuracy | 0.8172 |
| Precision | 0.6197 |
| Recall | 0.8560 |
| F1-Score | 0.7189 |
| ROC-AUC | 0.9127 |

### Confusion Matrix

| | Predicted Not Canceled | Predicted Canceled |
|---|---:|---:|
| Actual Not Canceled | 10148 | 2495 |
| Actual Canceled | 684 | 4065 |

### Model Explainability

SHAP was used to understand feature contributions and
identify the most influential features affecting predictions.

### Current Project Status

Completed:
- Data Understanding and Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Model Training and Comparison
- XGBoost Hyperparameter Tuning
- SHAP Explainability Analysis

Next Steps:
- Threshold Optimization
- Final Model Selection
- Model Saving
- Streamlit Deployment

