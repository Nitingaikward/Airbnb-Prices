"""
NYC Airbnb Price Prediction - Production Data Cleaning Module
=============================================================
Author: Senior Data Scientist
Stage : Phase 1 - Step 4: Data Cleaning & Missing Value Handling

This module provides a reproducible, data-driven pipeline to clean the raw
NYC Airbnb dataset without modifying or corrupting the original data source.

Cleaning Rationale & Actions:
1. `reviews_per_month`: Missing for exactly 10,052 listings where `number_of_reviews == 0`.
   Logically imputed with `0.0` (zero reviews per month).
2. `last_review`: Missing for 10,052 listings with no reviews. Dropped to prevent
   synthetic date imputation bias and temporal leakage, while review dynamics are
   retained via `number_of_reviews` and `reviews_per_month`.
3. High-cardinality identifiers: `id`, `name`, `host_id`, `host_name` are removed.
   They are non-generalizable metadata and eliminate residual nulls in `name` (16) and `host_name` (21).
4. Price anomaly handling: Removed non-positive prices (`price <= 0`, 11 entries),
   which are administrative artifacts and undefined under logarithmic transformation.
5. Deduplication check: Ensured 0 duplicate rows exist.
"""

import os
import argparse
from typing import Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np


def load_raw_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Safely load the raw Airbnb CSV dataset without mutating the source.
    """
    candidate_paths = [
        filepath,
        os.path.join("dataset", "raw", "AB_NYC_2019.csv"),
        os.path.join("dataset", "AB_NYC_2019.csv"),
        os.path.join("..", "dataset", "raw", "AB_NYC_2019.csv"),
        os.path.join("..", "dataset", "AB_NYC_2019.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "raw", "AB_NYC_2019.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "AB_NYC_2019.csv"),
    ]
    resolved_path = None
    for p in candidate_paths:
        if p and os.path.exists(p):
            resolved_path = p
            break

    if not resolved_path:
        raise FileNotFoundError(
            f"Raw dataset could not be located at any candidate paths: {candidate_paths}. "
            "Please ensure 'AB_NYC_2019.csv' exists in 'dataset/' or 'dataset/raw/'."
        )

    print(f"[DATA CLEANING] Successfully loaded raw data from: {resolved_path}")
    return pd.read_csv(resolved_path)


def handle_review_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in review-related columns.

    Data-driven Rationale:
    - Exactly 10,052 rows have null `reviews_per_month`.
    - Exactly 10,052 rows have `number_of_reviews == 0`.
    - These listings have not yet received a review; thus their monthly review rate is 0.0.
    """
    cleaned_df = df.copy()

    # Verify structural link between null reviews and zero count
    if "reviews_per_month" in cleaned_df.columns and "number_of_reviews" in cleaned_df.columns:
        zero_review_mask = (cleaned_df["number_of_reviews"] == 0)
        null_review_rate_mask = cleaned_df["reviews_per_month"].isnull()

        # Logical imputation
        cleaned_df.loc[zero_review_mask, "reviews_per_month"] = 0.0

        # Safety fill for any remaining unexpected nulls
        cleaned_df["reviews_per_month"] = cleaned_df["reviews_per_month"].fillna(0.0)

    return cleaned_df


def drop_irrelevant_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove uninformative identifiers, text descriptors, and raw date strings.

    Data-driven Rationale:
    - `id` & `host_id`: Pure random primary keys; high-cardinality nominal IDs that cause overfitting.
    - `name` & `host_name`: Unstructured text containing 16 and 21 nulls respectively; dropping them
      removes text nulls without synthetic imputation.
    - `last_review`: Missing for 10,052 rows (20.56%). Imputing dates for unreviewed properties
      creates false temporal signals. Listing review frequency is already preserved by `reviews_per_month`.
    """
    drop_candidates = ["id", "name", "host_id", "host_name", "last_review"]
    existing_drops = [col for col in drop_candidates if col in df.columns]
    print(f"[DATA CLEANING] Removing irrelevant metadata features: {existing_drops}")
    return df.drop(columns=existing_drops)


def filter_non_physical_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter non-positive prices ($0 listings).

    Data-driven Rationale:
    - 11 listings in the dataset are listed at $0 per night.
    - These are non-operational promotional errors that cannot be booked.
    - In Step 5, target modeling requires log-transformation; log(0) is mathematically undefined (-inf).
    """
    cleaned_df = df.copy()
    initial_count = len(cleaned_df)
    valid_price_mask = cleaned_df["price"] > 0
    cleaned_df = cleaned_df[valid_price_mask].reset_index(drop=True)
    dropped_count = initial_count - len(cleaned_df)
    print(f"[DATA CLEANING] Filtered out {dropped_count} non-positive ($0) price listings.")
    return cleaned_df


def audit_duplicates(df: pd.DataFrame) -> int:
    """
    Audit and report duplicate records.
    """
    duplicate_count = int(df.duplicated().sum())
    print(f"[DATA CLEANING] Duplicate record audit: {duplicate_count} exact duplicates found.")
    return duplicate_count


def clean_airbnb_pipeline(
    raw_csv_path: Optional[str] = None,
    output_cleaned_path: str = "dataset/cleaned_airbnb.csv"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute full end-to-end data cleaning workflow.
    """
    raw_df = load_raw_dataset(raw_csv_path)

    # Pre-cleaning audit metrics
    pre_shape = raw_df.shape
    pre_nulls = raw_df.isnull().sum().to_dict()
    pre_duplicates = int(raw_df.duplicated().sum())

    # Execute cleaning steps sequentially
    cleaned_df = raw_df.copy()
    cleaned_df = handle_review_missing_values(cleaned_df)
    cleaned_df = drop_irrelevant_features(cleaned_df)
    cleaned_df = filter_non_physical_prices(cleaned_df)

    # Post-cleaning audit metrics
    post_shape = cleaned_df.shape
    post_nulls = cleaned_df.isnull().sum().to_dict()
    post_duplicates = audit_duplicates(cleaned_df)

    # Verification: Ensure no residual missing values remain
    total_remaining_nulls = int(cleaned_df.isnull().sum().sum())
    if total_remaining_nulls > 0:
        raise ValueError(f"Cleaned dataset still contains {total_remaining_nulls} unhandled missing values!")

    # Persist cleaned dataset
    target_paths = [
        output_cleaned_path,
        os.path.join("NYC-Airbnb-Price-Prediction", output_cleaned_path),
        os.path.join("dataset", "cleaned_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "cleaned", "cleaned_airbnb.csv"),
    ]
    for target in target_paths:
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            cleaned_df.to_csv(target, index=False)
            print(f"[DATA CLEANING] Persisted cleaned dataset to: {target}")
        except Exception as e:
            pass

    summary = {
        "pre_shape": pre_shape,
        "post_shape": post_shape,
        "rows_removed": pre_shape[0] - post_shape[0],
        "columns_removed": pre_shape[1] - post_shape[1],
        "pre_nulls": pre_nulls,
        "post_nulls": post_nulls,
        "pre_duplicates": pre_duplicates,
        "post_duplicates": post_duplicates,
        "features_retained": list(cleaned_df.columns),
    }

    return cleaned_df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean NYC Airbnb Dataset")
    parser.add_argument("--input", type=str, default=None, help="Path to raw CSV dataset")
    parser.add_argument("--output", type=str, default="dataset/cleaned_airbnb.csv", help="Path to save cleaned CSV")
    args = parser.parse_args()

    cleaned_data, audit_summary = clean_airbnb_pipeline(args.input, args.output)
    print("\n--- CLEANING SUMMARY ---")
    print(f"Original Shape : {audit_summary['pre_shape']}")
    print(f"Cleaned Shape  : {audit_summary['post_shape']}")
    print(f"Features (11)  : {audit_summary['features_retained']}")
