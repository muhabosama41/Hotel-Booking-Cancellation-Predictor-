# 🏨 Hotel Booking Cancellation Predictor

An end-to-end Machine Learning project that predicts whether a hotel reservation is likely to be canceled.

The project uses the Hotel Booking Demand dataset, performs data cleaning and feature engineering, trains and evaluates multiple machine learning models, and deploys the selected model through an interactive Streamlit web application.

## 🎯 Project Objectives

- Understand and analyze hotel booking data.
- Clean missing values, duplicates, and anomalies.
- Explore factors affecting booking cancellations.
- Build and compare Machine Learning models.
- Optimize the classification threshold.
- Deploy the final model using Streamlit.

## 📁 Project Structure

```text
Hotel-Booking-Cancellation-Predictor/
│
├── data/
│   ├── raw/
│   │   └── hotel_bookings.csv
│   │
│   └── processed/
│       └── hotel_bookings_cleaned.csv
│
├── notebooks/
│   ├── 01_data_understanding_cleaning_eda.ipynb
│   └── 02_feature_engineering.ipynb
│
├── models/
│   ├── hotel_cancellation_pipeline.joblib
│   ├── model_metadata.json
│   ├── validation_model_comparison.csv
│   ├── random_forest_thresholds.csv
│   └── tuned_xgboost_thresholds.csv
│
├── app/
│   └── app.py
│
├── final_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset Description

The project uses the Hotel Booking Demand dataset.

The target variable is:

- `is_canceled`: Indicates whether a booking was canceled.
  - `0`: Not Canceled
  - `1`: Canceled

The original dataset contains 119,390 records.

## 🧹 Data Cleaning

The following preprocessing steps were performed:

- Removed duplicate records.
- Dropped `company` due to a high percentage of missing values.
- Filled missing `agent` values with `0`.
- Filled missing `children` values with `0`.
- Replaced missing `country` values with `Unknown`.
- Removed bookings with zero guests.
- Removed extreme ADR outliers.
- Standardized categorical values.
- Converted relevant columns to appropriate data types.
- Removed `reservation_status` and `reservation_status_date` to prevent target leakage.

The cleaned dataset is stored in:

`data/processed/hotel_bookings_cleaned.csv`

## 🔍 Exploratory Data Analysis (EDA)

Important findings:

1. **Deposit Type:** Deposit type is strongly associated with cancellation behavior.
2. **Lead Time:** Bookings made further in advance tend to have higher cancellation rates.
3. **Market Segment:** Cancellation behavior varies across market segments.
4. **Previous Cancellations:** Customers with previous cancellations are more likely to cancel again.

## ⚙️ Feature Engineering

The following features were created:

- `total_guests`: Total number of adults, children, and babies.
- `total_nights`: Total weekend and weekday nights.
- `is_weekend_stay`: Indicates whether the booking includes weekend nights.
- `has_previous_cancellations`: Indicates whether the customer has previous cancellations.

## 🤖 Machine Learning Models

The project explores the following algorithms:

- Logistic Regression
- Random Forest
- XGBoost

The final modeling pipeline compares a tuned XGBoost model with Random Forest.

### Model Training Strategy

The dataset was divided into:

| Dataset | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

RandomizedSearchCV with 3-fold cross-validation was used for XGBoost hyperparameter tuning.

The best cross-validation ROC-AUC score was approximately **0.911**.

### Final Model Selection

The tuned XGBoost model achieved the best validation F1-score and was selected as the final model.

The decision threshold was optimized using the validation dataset.

- Selected Model: Tuned XGBoost
- Optimized Threshold: 0.61
- Validation F1-score: 0.7286
- Validation ROC-AUC: 0.9141

## 📈 Final Test Results

The final model was evaluated on the independent test dataset.

| Metric | Score |
|---|---:|
| Accuracy | 84.57% |
| Precision | 69.47% |
| Recall | 77.57% |
| F1-Score | 73.30% |
| ROC-AUC | 91.57% |

### Confusion Matrix

| | Predicted Not Canceled | Predicted Canceled |
|---|---:|---:|
| Actual Not Canceled | 11024 | 1619 |
| Actual Canceled | 1065 | 3684 |

These results represent the final test-set evaluation.

## 🔬 Model Explainability

SHAP analysis was used during the project to understand feature contributions and identify factors influencing cancellation predictions.

## 🌐 Streamlit Web Application

The project includes an interactive web application built with Streamlit.

### Main Features

- Modern dashboard interface.
- Hotel booking information form.
- Guest and customer history inputs.
- Cancellation probability prediction.
- Canceled / Not Canceled classification.
- Optimized decision threshold display.
- Model performance metrics.

The application loads the saved preprocessing and classification pipeline to make predictions on new booking information.

## 🚀 Installation and Setup

### 1. Clone or Download the Project

Open the project folder in VS Code.

### 2. Install Dependencies

Run:

```bash
python -m pip install -r requirements.txt
```

### 3. Train the Final Model

From the project root directory, run:

```bash
python final_model.py
```

This generates the model files inside the `models/` directory.

### 4. Run the Streamlit Application

Run:

```bash
python -m streamlit run app/app.py
```

Open the application in your browser:

`http://localhost:8501`

## 💾 Saved Model Files

The final training script generates:

- `hotel_cancellation_pipeline.joblib`: Saved preprocessing and classification pipeline.
- `model_metadata.json`: Selected model information and optimized threshold.
- `validation_model_comparison.csv`: Validation model comparison.
- `random_forest_thresholds.csv`: Random Forest threshold evaluation.
- `tuned_xgboost_thresholds.csv`: Tuned XGBoost threshold evaluation.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- SHAP
- Joblib
- Streamlit
- Jupyter Notebook

## ✅ Project Status

Completed:

- Data Understanding and Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Model Training and Comparison
- XGBoost Hyperparameter Tuning
- Threshold Optimization
- Final Model Selection
- Model Evaluation
- Model Saving
- Streamlit Deployment

## 👥 Team

Hotel Booking Cancellation Predictor Project.