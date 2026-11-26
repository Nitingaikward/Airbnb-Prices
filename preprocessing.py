"""
NYC Airbnb Price Prediction - Feature Selection and Preprocessing Module
========================================================================
Author: Senior Machine Learning Engineer
Stage : Phase 1 - Step 6: Feature Selection & Categorical Encoding

This module provides a production-grade, Scikit-Learn based feature engineering
and transformation pipeline that prevents data leakage and guarantees mathematical
regularity for Ordinary Least Squares (OLS) Linear Regression.

Key Implementations:
1. Target Isolation: 'price' is designated exclusively as the dependent variable (y).
2. Cardinality Filtering: 'neighbourhood' (221 levels) is excluded to avert the
   Curse of Dimensionality, while 'neighbourhood_group' (5 boroughs) is retained.
3. Categorical Encoding: OneHotEncoder with drop='first' applied to 'neighbourhood_group'
   and 'room_type' to circumvent the Dummy Variable Trap (perfect multicollinearity).
4. Feature Scaling: StandardScaler applied to continuous/discrete numerical features.
5. Strict Leakage Prevention: ColumnTransformer is fitted solely on X_train.
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


TARGET_COLUMN: str = "price"

EXCLUDED_COLUMNS: List[str] = [
    "neighbourhood",  # High-cardinality nominal variable (221 distinct levels)
]

CATEGORICAL_FEATURES: List[str] = [
    "neighbourhood_group",  # 5 NYC Boroughs
    "room_type",            # 3 Accommodation Categories
]

NUMERICAL_FEATURES: List[str] = [
    "latitude",                       # Geospatial north/south continuous coordinate
    "longitude",                      # Geospatial east/west continuous coordinate
    "minimum_nights",                 # Discrete booking requirement (days)
    "number_of_reviews",              # Discrete cumulative review count
    "reviews_per_month",              # Continuous normalized monthly review velocity
    "calculated_host_listings_count", # Discrete host portfolio scale
    "availability_365",               # Discrete annual calendar supply (days)
]


def load_processed_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load outlier-treated processed dataset from disk.
    """
    candidates = [
        filepath,
        os.path.join("dataset", "processed_airbnb.csv"),
        os.path.join("..", "dataset", "processed_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "processed_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "processed", "processed_airbnb.csv"),
    ]
    resolved = None
    for c in candidates:
        if c and os.path.exists(c):
            resolved = c
            break

    if not resolved:
        raise FileNotFoundError(
            f"Processed dataset not found at candidate paths: {candidates}. "
            "Please run 'src/outlier_treatment.py' first."
        )

    print(f"[PREPROCESSING] Successfully loaded dataset from: {resolved}")
    return pd.read_csv(resolved)


def build_preprocessor() -> ColumnTransformer:
    """
    Construct Scikit-Learn ColumnTransformer for numerical scaling and one-hot encoding.

    Engineering Highlights:
    - Numerical: StandardScaler centers features at 0 with unit variance.
    - Categorical: OneHotEncoder(drop='first') encodes k categories into k-1 binary
      indicator columns, strictly avoiding the Dummy Variable Trap.
    """
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def transform_target(y: pd.Series) -> np.ndarray:
    """
    Apply log1p transformation to stabilize variance in the target price.
    """
    return np.log1p(y.values)


def inverse_transform_target(y_log: np.ndarray) -> np.ndarray:
    """
    Invert log1p back to natural dollar values.
    """
    return np.expm1(y_log)


def prepare_datasets(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    log_target: bool = True
) -> Dict[str, Any]:
    """
    Execute feature selection, train-test splitting, and transformer fitting.

    Strict Leakage Guard:
    - Feature transformers are fitted EXCLUSIVELY on X_train.
    - X_test is transformed using the train-fitted transformers.
    """
    # 1. Feature Selection & Target Separation
    feature_cols = [c for c in CATEGORICAL_FEATURES + NUMERICAL_FEATURES if c in df.columns]
    X = df[feature_cols].copy()
    y_raw = df[TARGET_COLUMN].copy()

    y = transform_target(y_raw) if log_target else y_raw.values

    # 2. Train-Test Split prior to any transformation
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 3. Fit ColumnTransformer solely on X_train
    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train_raw)
    X_test_trans = preprocessor.transform(X_test_raw)

    # 4. Extract encoded feature names
    feature_names = preprocessor.get_feature_names_out().tolist()

    # 5. Integrity checks: NaNs and Infs
    assert np.isnan(X_train_trans).sum() == 0, "NaN values detected in X_train_trans!"
    assert np.isinf(X_train_trans).sum() == 0, "Infinite values detected in X_train_trans!"
    assert np.isnan(X_test_trans).sum() == 0, "NaN values detected in X_test_trans!"
    assert np.isinf(X_test_trans).sum() == 0, "Infinite values detected in X_test_trans!"

    print(f"[PREPROCESSING] Partitioned into Train ({len(X_train_trans):,} samples) and Test ({len(X_test_trans):,} samples)")
    print(f"[PREPROCESSING] Transformed input features: {len(feature_names)} numerical columns")

    return {
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train": X_train_trans,
        "X_test": X_test_trans,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    df_proc = load_processed_data()
    prep_data = prepare_datasets(df_proc)

    print("\n=======================================================")
    print("      FEATURE SELECTION & ENCODING VERIFICATION")
    print("=======================================================")
    print(f"Target Feature                : {TARGET_COLUMN}")
    print(f"Dropped High-Cardinality Cols : {EXCLUDED_COLUMNS}")
    print(f"Selected Categorical Features : {CATEGORICAL_FEATURES}")
    print(f"Selected Numerical Features   : {NUMERICAL_FEATURES}")
    print(f"Encoded Feature Dimension     : {len(prep_data['feature_names'])} columns")
    print("\nEncoded Feature Names:")
    for idx, name in enumerate(prep_data["feature_names"], 1):
        print(f"  {idx:2d}. {name}")
    print("=======================================================\n")
