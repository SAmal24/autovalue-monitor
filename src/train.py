from pathlib import Path
from time import perf_counter
import json
import os

import pandas as pd

from catboost import CatBoostRegressor

from baseline import (
    evaluate_model,
    evaluate_vehicle_segments
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

TARGET = "sellingprice"

RANDOM_STATE = 42

NUMERICAL_FEATURES = [
    "vehicle_age",
    "condition",
    "odometer",
    "odometer_suspect",
    "odometer_missing",
    "condition_missing",
    "is_next_model_year"
]

CATEGORICAL_FEATURES = [
    "make",
    "model",
    "trim",
    "body",
    "transmission",
    "state",
    "color",
    "interior"
]


# ==========================================
# 2. DATA LOADING
# ==========================================

def load_datasets():

    train = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    print("Training dataset:", train.shape)
    print("Validation dataset:", validation.shape)

    return train, validation


# ==========================================
# 3. FEATURE PREPARATION
# ==========================================

def prepare_features(
    df,
    numerical_features,
    categorical_features
):

    features = (
        numerical_features
        + categorical_features
    )

    X = df[features].copy()

    # Numerical missing values are handled
    # directly by CatBoost

    for column in numerical_features:

        X[column] = pd.to_numeric(
            X[column],
            errors="raise"
        ).astype(float)

    # CatBoost requires categorical values
    # to be represented as strings or integers

    for column in categorical_features:

        X[column] = (
            X[column]
            .astype("string")
            .fillna("__missing__")
            .astype(str)
        )

    return X


# ==========================================
# 4. MODEL CONFIGURATION
# ==========================================

def build_model():

    model = CatBoostRegressor(
        iterations=600,
        depth=8,
        learning_rate=0.1,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=RANDOM_STATE,
        thread_count=min(6, os.cpu_count() or 1),
        task_type="CPU",
        allow_writing_files=False,
        verbose=50
    )

    return model


# ==========================================
# 5. TRAINING FUNCTION
# ==========================================

def train_model(
    name,
    slug,
    train,
    validation,
    categorical_features
):

    print(f"\n========== {name.upper()} ==========")

    X_train = prepare_features(
        train,
        NUMERICAL_FEATURES,
        categorical_features
    )

    X_validation = prepare_features(
        validation,
        NUMERICAL_FEATURES,
        categorical_features
    )

    y_train = train[TARGET]

    y_validation = validation[TARGET]

    print("Training shape:", X_train.shape)

    print(
        "Validation shape:",
        X_validation.shape
    )

    model = build_model()

    start_time = perf_counter()

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(
            X_validation,
            y_validation
        ),
        early_stopping_rounds=50,
        use_best_model=True
    )

    training_time = (
        perf_counter() - start_time
    )

    # Validation predictions

    predictions = model.predict(
        X_validation
    )

    # Performance evaluation

    metrics = evaluate_model(
        y_validation,
        predictions
    )

    metrics["Model"] = name

    metrics["Training_Time_s"] = training_time

    metrics["Trees"] = model.tree_count_

    print("\n========== PERFORMANCE ==========")

    for metric, value in metrics.items():

        if metric != "Model":

            print(f"{metric}: {value:.4f}")

    # Feature importance

    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.get_feature_importance()
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    print("\n========== FEATURE IMPORTANCE ==========")

    print(
        importance.round(4).to_string(index=False)
    )

    importance.to_csv(
        REPORTS_DIR / f"{slug}_importance.csv",
        index=False
    )

    # Known versus unknown vehicles

    evaluate_vehicle_segments(
        train,
        validation,
        predictions
    )

    # Save the trained model

    model_path = MODELS_DIR / f"{slug}.cbm"

    model.save_model(str(model_path))

    print("\nModel saved to:", model_path)

    # Save the input feature configuration

    metadata = {
        "model_name": name,
        "target": TARGET,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": categorical_features,
        "missing_category": "__missing__",
        "random_state": RANDOM_STATE,
        "best_iteration": model.get_best_iteration(),
        "metrics": metrics
    }

    metadata_path = MODELS_DIR / f"{slug}.json"

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=float
        )

    return metrics


# ==========================================
# 6. MAIN EXPERIMENT
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Advanced model training\n")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, validation = load_datasets()

    experiments = [
        (
            "CatBoost Numerical",
            "catboost_numerical",
            []
        ),
        (
            "CatBoost Full",
            "catboost_full",
            CATEGORICAL_FEATURES
        )
    ]

    results = []

    for name, slug, categorical_features in experiments:

        metrics = train_model(
            name,
            slug,
            train,
            validation,
            categorical_features
        )

        results.append(metrics)

    advanced_results = pd.DataFrame(results)

    advanced_results.to_csv(
        REPORTS_DIR / "advanced_results.csv",
        index=False
    )

    # Compare against previous baseline models

    baseline_results = pd.read_csv(
        REPORTS_DIR / "baseline_results.csv"
    )

    comparison = pd.concat(
        [
            baseline_results,
            advanced_results
        ],
        ignore_index=True
    )

    comparison = comparison.sort_values("MAE")

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(
        comparison.round(4).to_string(index=False)
    )

    comparison.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\nBest validation model:")

    print(
        comparison.iloc[0]["Model"]
    )

    print(
        "Validation MAE:",
        round(comparison.iloc[0]["MAE"], 2)
    )

    print("\nAdvanced training completed successfully!")


if __name__ == "__main__":

    main()