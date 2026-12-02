from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
REPORTS_DIR = ROOT / "reports"

TARGET = "sellingprice"

FEATURES = [
    "vehicle_age",
    "condition",
    "odometer",
    "odometer_suspect",
    "odometer_missing",
    "condition_missing",
    "is_next_model_year"
]


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_datasets():

    train = pd.read_csv(DATA_DIR / "train.csv")

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    print("Training dataset:", train.shape)
    print("Validation dataset:", validation.shape)

    return train, validation


# ==========================================
# 3. PREPARE FEATURES AND TARGET
# ==========================================

def prepare_data(df):

    X = df[FEATURES].copy()

    y = df[TARGET].copy()

    return X, y


# ==========================================
# 4. EVALUATION METRICS
# ==========================================

def evaluate_model(y_true, y_pred):

    errors = (
        np.asarray(y_pred) - np.asarray(y_true)
    )

    return {
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "Median_AE": median_absolute_error(
            y_true, y_pred
        ),

        "R2": r2_score(
            y_true, y_pred
        ),

        "Mean_Bias": np.mean(errors)
    }


# ==========================================
# 5. BUILD BASELINE MODELS
# ==========================================

def build_models():

    models = {
        "Dummy Mean": DummyRegressor(
            strategy="mean"
        ),

        "Dummy Median": DummyRegressor(
            strategy="median"
        ),

        "Linear Regression": LinearRegression()
    }

    return models


# ==========================================
# 6. VEHICLE OVERLAP ANALYSIS
# ==========================================

def evaluate_vehicle_segments(
    train, validation, predictions
):

    train_vins = set(
        train["vin"].dropna()
    )

    valid_vins = validation["vin"].notna()

    known_vehicles = (
        valid_vins
        & validation["vin"].isin(train_vins)
    )

    unknown_vehicles = (
        valid_vins & ~known_vehicles
    )

    segments = {
        "Previously observed vehicles": known_vehicles,

        "Never observed vehicles": unknown_vehicles
    }

    print("\n========== VEHICLE SEGMENTS ==========")

    for name, mask in segments.items():

        if not mask.any():
            continue

        y_true = validation.loc[mask, TARGET]

        y_pred = predictions[mask.to_numpy()]

        metrics = evaluate_model(y_true, y_pred)

        print(f"\n{name}")

        print("Transactions:", mask.sum())

        print("MAE:", round(metrics["MAE"], 2))

        print("RMSE:", round(metrics["RMSE"], 2))


# ==========================================
# 7. MAIN TRAINING PIPELINE
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Baseline model training\n")

    train, validation = load_datasets()

    X_train, y_train = prepare_data(train)

    X_validation, y_validation = prepare_data(
        validation
    )

    print("\nTraining features:", X_train.shape)

    print("Validation features:", X_validation.shape)

    print("\nFeatures used:")

    for feature in FEATURES:
        print("-", feature)

    print("\nTraining target mean:")
    print(round(y_train.mean(), 2))

    print("\nTraining target median:")
    print(round(y_train.median(), 2))

    models = build_models()

    results = []

    for name, model in models.items():

        print(f"\n========== {name.upper()} ==========")

        pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                model
            )
        ])

        start_time = perf_counter()

        # Fit only on training data
        pipeline.fit(X_train, y_train)

        training_time = (
            perf_counter() - start_time
        )

        # Evaluate on validation data
        predictions = pipeline.predict(
            X_validation
        )

        metrics = evaluate_model(
            y_validation,
            predictions
        )

        metrics["Model"] = name

        metrics["Training_Time_s"] = training_time

        results.append(metrics)

        for metric, value in metrics.items():

            if metric != "Model":
                print(f"{metric}: {value:.4f}")

        if name == "Linear Regression":

            evaluate_vehicle_segments(
                train,
                validation,
                predictions
            )

    # ======================================
    # 8. COMPARE AND SAVE RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "Model",
            "MAE",
            "RMSE",
            "Median_AE",
            "R2",
            "Mean_Bias",
            "Training_Time_s"
        ]
    ]

    results_df = results_df.sort_values("MAE")

    print("\n========== MODEL COMPARISON ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        REPORTS_DIR / "baseline_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved to:")

    print(output_path)

    print("\nBaseline training completed successfully!")


if __name__ == "__main__":

    main()