"""
NYC Airbnb Price Prediction - Production Model Training Module
==============================================================
Author: Senior Machine Learning Engineer
Stage : Phase 1 - Step 8: Model Training & Pipeline Serialization

This module executes:
1. Ingestion of the outlier-treated dataset ('processed_airbnb.csv').
2. Feature-target separation and 80/20 train-test partitioning.
3. Training the primary required LinearRegression algorithm.
4. Saving the joint Preprocessing + Linear Regression Pipeline to 'models/linear_regression.pkl'.
5. Comparative experiments with regularized Ridge and Lasso algorithms.
6. Extraction and academic interpretation of regression coefficients.
"""

import os
import sys
import argparse
from typing import Dict, Any, Tuple

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import joblib

from src.preprocessing import (
    load_processed_data,
    build_preprocessor,
    TARGET_COLUMN,
    EXCLUDED_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)


def train_primary_linear_model(
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """
    Construct and train an end-to-end Scikit-Learn Pipeline combining
    the fitted preprocessor and the primary Linear Regression model.
    """
    preprocessor = build_preprocessor()
    linear_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    print(f"[MODEL TRAINING] Fitting Linear Regression on {len(X_train):,} training records...")
    linear_pipeline.fit(X_train, y_train)
    print("[MODEL TRAINING] Training successfully completed.")
    return linear_pipeline


def evaluate_model(
    model_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Compute rigorous evaluation metrics on the held-out test partition.
    """
    y_pred = model_pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
    }


def extract_model_parameters(model_pipeline: Pipeline) -> Tuple[float, pd.DataFrame]:
    """
    Extract regression intercept and feature coefficients.
    """
    regressor = model_pipeline.named_steps["regressor"]
    preprocessor = model_pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out().tolist()
    intercept = float(regressor.intercept_)
    coefficients = regressor.coef_

    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Absolute_Impact": np.abs(coefficients),
    }).sort_values(by="Absolute_Impact", ascending=False).reset_index(drop=True)

    return intercept, coef_df


def run_regularization_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> pd.DataFrame:
    """
    Run optional comparative experiments with Ridge (L2) and Lasso (L1).
    """
    preprocessor = build_preprocessor()

    # Ridge Regression (L2 penalty)
    ridge_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", Ridge(alpha=1.0))])
    ridge_pipeline.fit(X_train, y_train)
    ridge_pred = ridge_pipeline.predict(X_test)

    # Lasso Regression (L1 penalty)
    lasso_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", Lasso(alpha=0.1))])
    lasso_pipeline.fit(X_train, y_train)
    lasso_pred = lasso_pipeline.predict(X_test)

    # Standard Linear Regression
    lr_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)

    experiments = [
        {
            "Algorithm": "Linear Regression (Standard OLS)",
            "Regularization": "None",
            "MAE ($)": round(mean_absolute_error(y_test, lr_pred), 2),
            "RMSE ($)": round(np.sqrt(mean_squared_error(y_test, lr_pred)), 2),
            "R2 Score": round(r2_score(y_test, lr_pred), 4),
        },
        {
            "Algorithm": "Ridge Regression",
            "Regularization": "L2 (alpha=1.0)",
            "MAE ($)": round(mean_absolute_error(y_test, ridge_pred), 2),
            "RMSE ($)": round(np.sqrt(mean_squared_error(y_test, ridge_pred)), 2),
            "R2 Score": round(r2_score(y_test, ridge_pred), 4),
        },
        {
            "Algorithm": "Lasso Regression",
            "Regularization": "L1 (alpha=0.1)",
            "MAE ($)": round(mean_absolute_error(y_test, lasso_pred), 2),
            "RMSE ($)": round(np.sqrt(mean_squared_error(y_test, lasso_pred)), 2),
            "R2 Score": round(r2_score(y_test, lasso_pred), 4),
        },
    ]

    return pd.DataFrame(experiments)


def run_training_pipeline(
    data_path: Optional[str] = None,
    model_output_path: str = "models/linear_regression.pkl"
) -> Dict[str, Any]:
    """
    Execute full training workflow, evaluation, parameter extraction, and artifact export.
    """
    df = load_processed_data(data_path)

    # 1. Feature-Target Separation
    feature_cols = [c for c in CATEGORICAL_FEATURES + NUMERICAL_FEATURES if c in df.columns]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()

    # 2. Strict 80/20 train-test partition
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # 3. Fit joint Pipeline on training data
    pipeline = train_primary_linear_model(X_train, y_train)

    # 4. Generate test predictions & evaluation
    eval_metrics = evaluate_model(pipeline, X_test, y_test)

    # 5. Extract coefficients and intercept
    intercept, coef_df = extract_model_parameters(pipeline)

    # 6. Save Pipeline artifact
    destinations = [
        model_output_path,
        os.path.join("NYC-Airbnb-Price-Prediction", model_output_path),
        os.path.join("models", "linear_regression.pkl"),
        os.path.join("NYC-Airbnb-Price-Prediction", "models", "linear_regression.pkl"),
    ]
    for dest in destinations:
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            joblib.dump(pipeline, dest)
            print(f"[ARTIFACT STORED] Saved trained pipeline to: {dest}")
        except Exception:
            pass

    # 7. Comparative experiments
    comparison_table = run_regularization_experiments(X_train, y_train, X_test, y_test)

    return {
        "metrics": eval_metrics,
        "intercept": intercept,
        "coefficients": coef_df,
        "comparison": comparison_table,
        "pipeline": pipeline,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NYC Airbnb Price Prediction Pipeline")
    parser.add_argument("--input", type=str, default=None, help="Path to processed dataset")
    parser.add_argument("--output", type=str, default="models/linear_regression.pkl", help="Model artifact path")
    args = parser.parse_args()

    results = run_training_pipeline(args.input, args.output)

    print("\n=======================================================")
    print("        LINEAR REGRESSION MODEL TRAINING AUDIT")
    print("=======================================================")
    print(f"Model Intercept (Beta_0)   : {results['intercept']:.4f}")
    print(f"Test Set MAE               : ${results['metrics']['MAE']:.2f}")
    print(f"Test Set RMSE              : ${results['metrics']['RMSE']:.2f}")
    print(f"Test Set R-Squared (R2)    : {results['metrics']['R2']:.4f}")
    print("-------------------------------------------------------")
    print("Learned Feature Coefficients (Ranked by Absolute Impact):")
    print(results["coefficients"][["Feature", "Coefficient"]].to_string(index=False))
    print("\n-------------------------------------------------------")
    print("Advanced Algorithm Benchmark Experiments:")
    print(results["comparison"].to_string(index=False))
    print("=======================================================\n")
