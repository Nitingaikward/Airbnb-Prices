"""
NYC Airbnb Price Prediction - Outlier Identification and Treatment Module
========================================================================
Author: Machine Learning Engineer
Stage : Phase 1 - Step 5: Outlier Identification and Treatment

This module handles:
1. Statistical profiling (Min, Max, Mean, Median, IQR, 95th percentile) for
   target 'price' and key predictor 'minimum_nights'.
2. Generating before-treatment diagnostic plots (Histograms & Boxplots).
3. Applying domain-driven and statistical outlier thresholds:
   - Cap/Filter 'price' at the 95th percentile ($355.00).
   - Filter 'minimum_nights' >= 365 days (long-term annual leases).
4. Generating after-treatment diagnostic plots.
5. Exporting the processed dataset to 'dataset/processed_airbnb.csv'.
"""

import os
import argparse
from typing import Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.05)


def load_cleaned_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load cleaned dataset from disk.
    """
    candidates = [
        filepath,
        os.path.join("dataset", "cleaned_airbnb.csv"),
        os.path.join("..", "dataset", "cleaned_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "cleaned_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "cleaned", "cleaned_airbnb.csv"),
    ]
    resolved = None
    for c in candidates:
        if c and os.path.exists(c):
            resolved = c
            break

    if not resolved:
        raise FileNotFoundError(
            f"Cleaned dataset not found. Searched candidate paths: {candidates}. "
            "Please run 'src/data_cleaning.py' first."
        )

    print(f"[OUTLIER TREATMENT] Ingested cleaned data from: {resolved}")
    return pd.read_csv(resolved)


def calculate_feature_statistics(series: pd.Series, feature_name: str) -> Dict[str, float]:
    """
    Calculate comprehensive descriptive and distributional statistics.
    """
    q25 = float(series.quantile(0.25))
    q75 = float(series.quantile(0.75))
    p95 = float(series.quantile(0.95))
    iqr = float(q75 - q25)

    stats = {
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "q1_25th": q25,
        "q3_75th": q75,
        "iqr": iqr,
        "p95_95th": p95,
    }

    print(f"\n--- Statistical Distribution: {feature_name.upper()} ---")
    print(f"  Minimum         : {stats['min']:10.2f}")
    print(f"  Maximum         : {stats['max']:10.2f}")
    print(f"  Mean            : {stats['mean']:10.2f}")
    print(f"  Median          : {stats['median']:10.2f}")
    print(f"  Q1 (25th %)     : {stats['q1_25th']:10.2f}")
    print(f"  Q3 (75th %)     : {stats['q3_75th']:10.2f}")
    print(f"  IQR (Q3 - Q1)   : {stats['iqr']:10.2f}")
    print(f"  95th Percentile : {stats['p95_95th']:10.2f}")

    return stats


def plot_outlier_diagnostics(
    df: pd.DataFrame,
    stage_label: str,
    output_filename: str
) -> None:
    """
    Generate histograms and boxplots for 'price' and 'minimum_nights'.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Price Histogram
    sns.histplot(df["price"], bins=40, kde=True, color="#1f77b4", ax=axes[0, 0])
    axes[0, 0].set_title(f"Price Distribution ({stage_label})", fontsize=13, fontweight="bold")
    axes[0, 0].set_xlabel("Nightly Price ($ USD)")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].axvline(df["price"].median(), color="red", linestyle="--", label=f"Median: ${df['price'].median():.0f}")
    axes[0, 0].legend()

    # 2. Price Boxplot
    sns.boxplot(x=df["price"], color="#6baed6", ax=axes[0, 1])
    axes[0, 1].set_title(f"Price Boxplot ({stage_label})", fontsize=13, fontweight="bold")
    axes[0, 1].set_xlabel("Nightly Price ($ USD)")

    # 3. Minimum Nights Histogram
    sns.histplot(df["minimum_nights"], bins=40, kde=True, color="#2ca02c", ax=axes[1, 0])
    axes[1, 0].set_title(f"Minimum Nights Distribution ({stage_label})", fontsize=13, fontweight="bold")
    axes[1, 0].set_xlabel("Minimum Nights Required")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].axvline(df["minimum_nights"].median(), color="red", linestyle="--", label=f"Median: {df['minimum_nights'].median():.0f}N")
    axes[1, 0].legend()

    # 4. Minimum Nights Boxplot
    sns.boxplot(x=df["minimum_nights"], color="#74c476", ax=axes[1, 1])
    axes[1, 1].set_title(f"Minimum Nights Boxplot ({stage_label})", fontsize=13, fontweight="bold")
    axes[1, 1].set_xlabel("Minimum Nights Required")

    plt.tight_layout()

    report_dirs = [
        os.path.join("reports"),
        os.path.join("NYC-Airbnb-Price-Prediction", "reports"),
    ]
    for rd in report_dirs:
        try:
            os.makedirs(rd, exist_ok=True)
            fig.savefig(os.path.join(rd, output_filename), dpi=200)
        except Exception:
            pass

    plt.close(fig)
    print(f"[OUTLIER TREATMENT] Saved diagnostic figure to reports/{output_filename}")


def treat_outliers(
    df: pd.DataFrame,
    price_quantile: float = 0.95,
    max_minimum_nights: int = 365
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Filter extreme outliers according to assignment specification:
    1. Filter price > 95th percentile ($355.00).
    2. Filter minimum_nights >= 365 (annual/multi-year leasing).
    """
    initial_count = len(df)
    price_threshold = float(df["price"].quantile(price_quantile))

    # Masks
    price_outlier_mask = df["price"] > price_threshold
    nights_outlier_mask = df["minimum_nights"] >= max_minimum_nights

    price_outliers_count = int(price_outlier_mask.sum())
    nights_outliers_count = int(nights_outlier_mask.sum())
    both_outliers_count = int((price_outlier_mask & nights_outlier_mask).sum())

    valid_mask = (df["price"] <= price_threshold) & (df["minimum_nights"] < max_minimum_nights)
    processed_df = df[valid_mask].reset_index(drop=True)

    final_count = len(processed_df)
    total_removed = initial_count - final_count

    summary = {
        "initial_rows": initial_count,
        "final_rows": final_count,
        "total_removed": total_removed,
        "removal_pct": (total_removed / initial_count) * 100,
        "price_95th_threshold": price_threshold,
        "price_outliers_removed": price_outliers_count,
        "minimum_nights_threshold": max_minimum_nights,
        "nights_outliers_removed": nights_outliers_count,
        "overlap_count": both_outliers_count,
    }

    return processed_df, summary


def run_outlier_pipeline(
    input_path: Optional[str] = None,
    output_path: str = "dataset/processed_airbnb.csv"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Full outlier pipeline execution.
    """
    df_cleaned = load_cleaned_data(input_path)

    # 1. Calculate statistical summaries
    price_stats = calculate_feature_statistics(df_cleaned["price"], "Price ($ USD)")
    nights_stats = calculate_feature_statistics(df_cleaned["minimum_nights"], "Minimum Nights")

    # 2. Before-treatment diagnostics plot
    plot_outlier_diagnostics(df_cleaned, stage_label="Before Outlier Treatment", output_filename="outliers_before_treatment.png")

    # 3. Apply treatment
    df_processed, audit_summary = treat_outliers(df_cleaned, price_quantile=0.95, max_minimum_nights=365)

    # 4. After-treatment diagnostics plot
    plot_outlier_diagnostics(df_processed, stage_label="After Outlier Treatment (95th % Price & Nights < 365)", output_filename="outliers_after_treatment.png")

    # 5. Persist processed dataset
    destinations = [
        output_path,
        os.path.join("NYC-Airbnb-Price-Prediction", output_path),
        os.path.join("dataset", "processed_airbnb.csv"),
        os.path.join("NYC-Airbnb-Price-Prediction", "dataset", "processed", "processed_airbnb.csv"),
    ]
    for dest in destinations:
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            df_processed.to_csv(dest, index=False)
            print(f"[OUTLIER TREATMENT] Persisted processed dataset to: {dest}")
        except Exception:
            pass

    return df_processed, audit_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NYC Airbnb Outlier Treatment Pipeline")
    parser.add_argument("--input", type=str, default=None, help="Path to cleaned CSV")
    parser.add_argument("--output", type=str, default="dataset/processed_airbnb.csv", help="Path to save processed CSV")
    args = parser.parse_args()

    processed_data, summary_report = run_outlier_pipeline(args.input, args.output)
    print("\n=======================================================")
    print("         OUTLIER TREATMENT AUDIT RESULTS")
    print("=======================================================")
    print(f"Initial Cleaned Rows             : {summary_report['initial_rows']:,}")
    print(f"Price > 95th % (${summary_report['price_95th_threshold']:.2f})       : {summary_report['price_outliers_removed']:,} rows removed")
    print(f"Minimum Nights >= {summary_report['minimum_nights_threshold']} days      : {summary_report['nights_outliers_removed']:,} rows removed")
    print(f"Dual Outlier Violations          : {summary_report['overlap_count']:,} listings")
    print(f"Total Outliers Dropped           : {summary_report['total_removed']:,} rows ({summary_report['removal_pct']:.2f}%)")
    print(f"Final Processed Dataset Shape    : {processed_data.shape} (Rows: {processed_data.shape[0]:,}, Cols: {processed_data.shape[1]})")
    print("=======================================================\n")
