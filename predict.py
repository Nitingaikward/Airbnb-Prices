"""
NYC Airbnb Price Prediction - Production Inference Script
=========================================================
Author: Senior Machine Learning Engineer
Stage : Phase 1 - Step 8: CLI Inference & Model Serving

This script loads the trained end-to-end Pipeline (preprocessor + model)
from 'models/linear_regression.pkl' and generates real-time price predictions
for new, unseen listing parameters.
"""

import os
import sys
import argparse
from typing import Dict, Any, Union
import pandas as pd
import numpy as np
import joblib

DEFAULT_MODEL_PATH = os.path.join("models", "linear_regression.pkl")


def resolve_model_path(path: str = DEFAULT_MODEL_PATH) -> str:
    """
    Search across potential model candidate locations.
    """
    candidates = [
        path,
        os.path.join("NYC-Airbnb-Price-Prediction", path),
        os.path.join("models", "linear_regression.pkl"),
        os.path.join("..", "models", "linear_regression.pkl"),
        os.path.join("NYC-Airbnb-Price-Prediction", "models", "linear_regression.pkl"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"Model artifact not found. Checked: {candidates}. "
        "Please run 'src/train_model.py' to train and save the model first."
    )


def load_pipeline(model_path: str = DEFAULT_MODEL_PATH):
    """
    Load saved Pipeline bundle from disk.
    """
    resolved = resolve_model_path(model_path)
    return joblib.load(resolved)


def predict_price(
    features: Union[Dict[str, Any], pd.DataFrame],
    model_path: str = DEFAULT_MODEL_PATH
) -> float:
    """
    Predict nightly price in USD given raw listing attributes.
    """
    pipeline = load_pipeline(model_path)

    if isinstance(features, dict):
        df_input = pd.DataFrame([features])
    else:
        df_input = features.copy()

    # Pipeline handles scaling and one-hot encoding internally
    predicted_val = float(pipeline.predict(df_input)[0])

    # Floor at $10.00 minimum realistic booking
    return float(np.round(np.maximum(10.0, predicted_val), 2))


def main():
    parser = argparse.ArgumentParser(description="Estimate NYC Airbnb Nightly Price")
    parser.add_argument("--neighbourhood_group", type=str, default="Manhattan",
                        choices=["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
    parser.add_argument("--room_type", type=str, default="Entire home/apt",
                        choices=["Entire home/apt", "Private room", "Shared room"])
    parser.add_argument("--latitude", type=float, default=40.7580)
    parser.add_argument("--longitude", type=float, default=-73.9855)
    parser.add_argument("--minimum_nights", type=int, default=2)
    parser.add_argument("--number_of_reviews", type=int, default=25)
    parser.add_argument("--reviews_per_month", type=float, default=1.5)
    parser.add_argument("--calculated_host_listings_count", type=int, default=1)
    parser.add_argument("--availability_365", type=int, default=180)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)

    args = parser.parse_args()

    input_payload = {
        "neighbourhood_group": args.neighbourhood_group,
        "latitude": args.latitude,
        "longitude": args.longitude,
        "room_type": args.room_type,
        "minimum_nights": args.minimum_nights,
        "number_of_reviews": args.number_of_reviews,
        "reviews_per_month": args.reviews_per_month,
        "calculated_host_listings_count": args.calculated_host_listings_count,
        "availability_365": args.availability_365,
    }

    try:
        price = predict_price(input_payload, model_path=args.model_path)
        print("\n=======================================================")
        print("          NYC AIRBNB PRICE ESTIMATION RESULT")
        print("=======================================================")
        for k, v in input_payload.items():
            print(f"  {k:32s}: {v}")
        print("-------------------------------------------------------")
        print(f"  ESTIMATED NIGHTLY PRICE        : USD {price:.2f}")
        print(f"  ESTIMATED 3-NIGHT STAY TOTAL   : USD {price * 3:.2f}")
        print("=======================================================")
    except Exception as err:
        print(f"Prediction Error: {err}")


if __name__ == "__main__":
    main()
