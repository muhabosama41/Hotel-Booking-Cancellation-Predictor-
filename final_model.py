"""Train, select, evaluate, and save the final hotel cancellation model.

Run from the project root:
    python final_model.py

The data is split into train/validation/test. Hyperparameter tuning and fitting
use training data only; validation chooses the model and decision threshold;
test is used once for final evaluation.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "hotel_bookings_cleaned.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42


def prepare_data(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\nPut hotel_bookings_cleaned.csv in data/processed/"
        )
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["is_weekend_stay"] = (df["stays_in_weekend_nights"] > 0).astype(int)
    df["has_previous_cancellations"] = (df["previous_cancellations"] > 0).astype(int)

    # Keep the same target and leakage-related feature exclusions as the team's notebook.
    X = df.drop(columns=["is_canceled", "assigned_room_type"])
    y = df["is_canceled"].astype(int)
    X["agent"] = X["agent"].astype(str)
    return X, y


def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numerical = X.select_dtypes(include=["number"]).columns.tolist()
    transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return transformer


def metrics_at_threshold(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


def find_best_f1_threshold(y_true, probabilities):
    # Evaluate a practical range; include the default 0.50 threshold.
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = [metrics_at_threshold(y_true, probabilities, t) for t in thresholds]
    table = pd.DataFrame(rows)
    # Highest F1; if tied, prefer the threshold with higher recall.
    best = table.sort_values(["f1", "recall"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def main():
    X, y = prepare_data(DATA_PATH)
    print(f"Data after duplicate removal: {X.shape}; target counts: {y.value_counts().to_dict()}")

    # 60% train, 20% validation, 20% final test. Test is not used for selection.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"Train: {len(X_train):,} | Validation: {len(X_valid):,} | Test: {len(X_test):,}")

    preprocessor = build_preprocessor(X_train)
    scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Tune XGBoost using training data only. Preprocessing is inside the pipeline,
    # so each CV fold fits its own transformer and avoids preprocessing leakage.
    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=scale_weight, random_state=RANDOM_STATE,
            n_jobs=-1, tree_method="hist"
        )),
    ])
    param_dist = {
        "model__n_estimators": [300, 400, 500, 700],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__gamma": [0, 0.1, 0.3],
        "model__reg_lambda": [1, 5, 10],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        xgb_pipeline, param_distributions=param_dist, n_iter=20,
        scoring="roc_auc", cv=cv, random_state=RANDOM_STATE,
        n_jobs=1, verbose=1,
    )
    print("\nTuning XGBoost on training data...")
    search.fit(X_train, y_train)
    tuned_xgb = search.best_estimator_
    print("Best CV ROC-AUC:", round(search.best_score_, 4))
    print("Best parameters:", search.best_params_)

    # Compare Random Forest and tuned XGBoost using validation only.
    rf_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("model", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE,
            n_jobs=-1
        )),
    ])
    print("\nFitting Random Forest...")
    rf_pipeline.fit(X_train, y_train)

    candidates = {"Random Forest": rf_pipeline, "Tuned XGBoost": tuned_xgb}
    validation_results = []
    thresholds = {}
    for name, pipeline in candidates.items():
        valid_prob = pipeline.predict_proba(X_valid)[:, 1]
        threshold, threshold_table = find_best_f1_threshold(y_valid, valid_prob)
        selected = metrics_at_threshold(y_valid, valid_prob, threshold)
        default = metrics_at_threshold(y_valid, valid_prob, 0.50)
        thresholds[name] = threshold
        validation_results.append({
            "model": name,
            "best_threshold": threshold,
            "validation_precision": selected["precision"],
            "validation_recall": selected["recall"],
            "validation_f1": selected["f1"],
            "validation_roc_auc": selected["roc_auc"],
            "f1_at_0.50": default["f1"],
        })
        threshold_table.to_csv(MODEL_DIR / f"{name.lower().replace(' ', '_')}_thresholds.csv", index=False)

    comparison = pd.DataFrame(validation_results).sort_values(
        ["validation_f1", "validation_recall"], ascending=False
    )
    print("\nValidation model comparison (threshold selected on validation):")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    winner_name = str(comparison.iloc[0]["model"])
    winner_threshold = thresholds[winner_name]
    print(f"\nSelected model: {winner_name}; selected threshold: {winner_threshold:.2f}")

    # Refit selected pipeline on train + validation, then evaluate test exactly once.
    X_train_valid = pd.concat([X_train, X_valid], axis=0)
    y_train_valid = pd.concat([y_train, y_valid], axis=0)
    final_pipeline = candidates[winner_name]
    final_pipeline.fit(X_train_valid, y_train_valid)

    test_prob = final_pipeline.predict_proba(X_test)[:, 1]
    test_result = metrics_at_threshold(y_test, test_prob, winner_threshold)
    test_pred = (test_prob >= winner_threshold).astype(int)
    print("\nFINAL TEST RESULTS (one-time evaluation):")
    for key, value in test_result.items():
        print(f"{key}: {value:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, test_pred))
    print("\nClassification report:")
    print(classification_report(y_test, test_pred, zero_division=0))

    model_path = MODEL_DIR / "hotel_cancellation_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)
    metadata = {
        "selected_model": winner_name,
        "threshold": winner_threshold,
        "target": "is_canceled",
        "positive_class": 1,
        "features_excluded": ["is_canceled", "assigned_room_type"],
        "validation_selection_metric": "F1-score (tie-break: Recall)",
        "test_metrics": test_result,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    comparison.to_csv(MODEL_DIR / "validation_model_comparison.csv", index=False)

    # Verify that the saved pipeline can be loaded and make a prediction.
    loaded_pipeline = joblib.load(model_path)
    sample = X_test.iloc[[0]]
    sample_probability = float(loaded_pipeline.predict_proba(sample)[0, 1])
    sample_prediction = int(sample_probability >= winner_threshold)
    print("\nSaved model test:", model_path)
    print(f"Loaded-model sample probability: {sample_probability:.4f}")
    print("Loaded-model sample prediction:", "Canceled" if sample_prediction else "Not Canceled")
    print("Model training and evaluation completed.")


if __name__ == "__main__":
    main()
