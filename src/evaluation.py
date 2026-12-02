from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from baseline import evaluate_model
from train import prepare_features


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "catboost_full.cbm"
METADATA_PATH = MODELS_DIR / "catboost_full.json"

TARGET = "sellingprice"

MIN_SEGMENT_SIZE = 100


# ==========================================
# 2. LOAD MODEL AND METADATA
# ==========================================

def load_model():

    model = CatBoostRegressor()

    model.load_model(str(MODEL_PATH))

    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("Model:", metadata["model_name"])

    print("Number of trees:", model.tree_count_)

    return model, metadata


# ==========================================
# 3. LOAD DATASETS
# ==========================================

def load_datasets():

    train_df = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    test_df = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    print("Training dataset:", train_df.shape)

    print("Validation dataset:", validation_df.shape)

    print("Test dataset:", test_df.shape)

    return train_df, validation_df, test_df


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(
    model,
    metadata,
    df,
    train_vins,
    split_name
):

    numerical_features = metadata[
        "numerical_features"
    ]

    categorical_features = metadata[
        "categorical_features"
    ]

    X = prepare_features(
        df,
        numerical_features,
        categorical_features
    )

    assert list(X.columns) == list(
        model.feature_names_
    )

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()

    results = X.copy()

    results["sale_date"] = pd.to_datetime(
        df["sale_date"],
        utc=True
    )

    results["actual_price"] = df[TARGET].to_numpy()

    results["predicted_price"] = predictions

    results["error"] = (
        results["predicted_price"]
        - results["actual_price"]
    )

    results["absolute_error"] = (
        results["error"].abs()
    )

    results["month"] = (
        results["sale_date"]
        .dt.strftime("%Y-%m")
    )

    results["dataset"] = split_name

    results["vehicle_segment"] = np.where(
        df["vin"].isna(),
        "Unknown VIN",
        np.where(
            df["vin"].isin(train_vins),
            "Previously observed",
            "Never observed"
        )
    )

    print(
        f"{split_name} predictions:",
        len(results)
    )

    print(
        "Non-positive predictions:",
        (predictions <= 0).sum()
    )

    return results


# ==========================================
# 5. EXTENDED PERFORMANCE METRICS
# ==========================================

def calculate_metrics(df):

    metrics = evaluate_model(
        df["actual_price"],
        df["predicted_price"]
    )

    metrics["Transactions"] = len(df)

    metrics["Mean_Actual_Price"] = (
        df["actual_price"].mean()
    )

    metrics["Mean_Predicted_Price"] = (
        df["predicted_price"].mean()
    )

    metrics["Overestimation_Rate_pct"] = (
        (df["error"] > 0).mean() * 100
    )

    metrics["Underestimation_Rate_pct"] = (
        (df["error"] < 0).mean() * 100
    )

    return metrics


# ==========================================
# 6. MONTHLY PERFORMANCE MONITORING
# ==========================================

def evaluate_monthly_performance(
    test_results,
    reference_mae
):

    rows = []

    for month, group in test_results.groupby(
        "month",
        sort=True
    ):

        if len(group) < 2:
            continue

        metrics = calculate_metrics(group)

        metrics["Month"] = month

        metrics["MAE_Change_pct"] = (
            (metrics["MAE"] - reference_mae)
            / reference_mae
            * 100
        )

        rows.append(metrics)

    monthly = pd.DataFrame(rows)

    columns = [
        "Month",
        "Transactions",
        "MAE",
        "RMSE",
        "Median_AE",
        "R2",
        "Mean_Bias",
        "MAE_Change_pct",
        "Mean_Actual_Price",
        "Mean_Predicted_Price",
        "Overestimation_Rate_pct",
        "Underestimation_Rate_pct"
    ]

    monthly = monthly[columns]

    return monthly


# ==========================================
# 7. PERFORMANCE BY MANUFACTURER
# ==========================================

def evaluate_manufacturers(test_results):

    rows = []

    for make, group in test_results.groupby(
        "make"
    ):

        if len(group) < MIN_SEGMENT_SIZE:
            continue

        metrics = calculate_metrics(group)

        metrics["Manufacturer"] = make

        rows.append(metrics)

    manufacturers = pd.DataFrame(rows)

    manufacturers = manufacturers.sort_values(
        "MAE",
        ascending=False
    )

    return manufacturers


# ==========================================
# 8. PERFORMANCE BY VEHICLE SEGMENT
# ==========================================

def evaluate_vehicle_segments(test_results):

    rows = []

    for segment, group in test_results.groupby(
        "vehicle_segment"
    ):

        if len(group) < 2:
            continue

        metrics = calculate_metrics(group)

        metrics["Segment"] = segment

        rows.append(metrics)

    return pd.DataFrame(rows)


# ==========================================
# 9. MAIN EVALUATION PIPELINE
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Final model evaluation\n")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, metadata = load_model()

    train_df, validation_df, test_df = (
        load_datasets()
    )

    train_vins = set(
        train_df["vin"].dropna()
    )

    # Validation reference predictions

    validation_results = generate_predictions(
        model,
        metadata,
        validation_df,
        train_vins,
        "validation"
    )

    # Simulated production predictions

    test_results = generate_predictions(
        model,
        metadata,
        test_df,
        train_vins,
        "test"
    )

    # Global performance

    validation_metrics = calculate_metrics(
        validation_results
    )

    test_metrics = calculate_metrics(
        test_results
    )

    reference_mae = validation_metrics["MAE"]

    validation_metrics["Dataset"] = "Validation"

    test_metrics["Dataset"] = "Test"

    global_results = pd.DataFrame([
        validation_metrics,
        test_metrics
    ])

    print("\n========== GLOBAL PERFORMANCE ==========")

    print(
        global_results.round(4).to_string(
            index=False
        )
    )

    # Performance degradation

    mae_change = (
        (test_metrics["MAE"] - reference_mae)
        / reference_mae
        * 100
    )

    print("\n========== PERFORMANCE CHANGE ==========")

    print(
        "Reference MAE:",
        round(reference_mae, 2)
    )

    print(
        "Test MAE:",
        round(test_metrics["MAE"], 2)
    )

    print(
        "MAE change (%):",
        round(mae_change, 2)
    )

    # Monthly performance

    monthly = evaluate_monthly_performance(
        test_results,
        reference_mae
    )

    print("\n========== MONTHLY PERFORMANCE ==========")

    print(
        monthly[
            [
                "Month",
                "Transactions",
                "MAE",
                "RMSE",
                "R2",
                "Mean_Bias",
                "MAE_Change_pct"
            ]
        ].round(4).to_string(index=False)
    )

    # Manufacturer performance

    manufacturers = evaluate_manufacturers(
        test_results
    )

    print("\n========== TOP 10 HIGHEST MAE ==========")

    print(
        manufacturers[
            [
                "Manufacturer",
                "Transactions",
                "MAE",
                "Mean_Bias",
                "R2"
            ]
        ].head(10).round(2).to_string(index=False)
    )

    # Known vs unknown vehicles

    vehicle_segments = evaluate_vehicle_segments(
        test_results
    )

    print("\n========== VEHICLE SEGMENTS ==========")

    print(
        vehicle_segments[
            [
                "Segment",
                "Transactions",
                "MAE",
                "RMSE",
                "Mean_Bias"
            ]
        ].round(2).to_string(index=False)
    )

    # Save aggregated reports

    global_results.to_csv(
        REPORTS_DIR / "final_evaluation.csv",
        index=False
    )

    monthly.to_csv(
        REPORTS_DIR / "monthly_performance.csv",
        index=False
    )

    manufacturers.to_csv(
        REPORTS_DIR / "manufacturer_performance.csv",
        index=False
    )

    vehicle_segments.to_csv(
        REPORTS_DIR / "vehicle_segment_performance.csv",
        index=False
    )

    # Save predictions for future monitoring

    monitoring_results = pd.concat(
        [
            validation_results,
            test_results
        ],
        ignore_index=True
    )

    monitoring_results.to_csv(
        DATA_DIR / "monitoring_predictions.csv",
        index=False
    )

    print("\n========== GENERATED REPORTS ==========")

    print("final_evaluation.csv")
    print("monthly_performance.csv")
    print("manufacturer_performance.csv")
    print("vehicle_segment_performance.csv")
    print("monitoring_predictions.csv")

    print("\nTotal monitored transactions:")

    print(len(monitoring_results))

    print("\nFinal evaluation completed successfully!")


if __name__ == "__main__":
    main()