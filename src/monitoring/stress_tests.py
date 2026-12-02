from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from baseline import evaluate_model
from train import prepare_features

from data_drift import (
    build_drift_report,
    numerical_drift,
    get_drift_status
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42

MILEAGE_SHIFT = 60000

MISSING_MAKE_RATE = 0.40

PREDICTION_SHIFT = 3000

TARGET_MULTIPLIER = 0.75


# ==========================================
# 2. LOAD MODEL
# ==========================================

def load_model():

    model = CatBoostRegressor()

    model.load_model(
        str(MODELS_DIR / "catboost_full.cbm")
    )

    with open(
        MODELS_DIR / "catboost_full.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return model, metadata


# ==========================================
# 3. PREDICTION PIPELINE
# ==========================================

def predict(model, metadata, df):

    X = prepare_features(
        df,
        metadata["numerical_features"],
        metadata["categorical_features"]
    )

    assert list(X.columns) == list(
        model.feature_names_
    )

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()

    return predictions


# ==========================================
# 4. PREPARE CONTROLLED EXPERIMENT
# ==========================================

def prepare_experiment():

    df = pd.read_csv(
        DATA_DIR / "monitoring_predictions.csv"
    )

    march = df[
        df["dataset"] == "validation"
    ].copy()

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = rng.permutation(len(march))

    midpoint = len(march) // 2

    reference = march.iloc[
        indices[:midpoint]
    ].reset_index(drop=True)

    control = march.iloc[
        indices[midpoint:]
    ].reset_index(drop=True)

    assert len(reference) + len(control) == len(march)

    return reference, control


# ==========================================
# 5. BUILD SCENARIOS
# ==========================================

def build_scenarios(model, metadata, control):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    scenarios = {}

    # S0: Unmodified control

    scenarios["S0_Control"] = control.copy()

    # S1: Mileage measurement corruption

    mileage = control.copy()

    mileage["odometer"] = (
        mileage["odometer"] + MILEAGE_SHIFT
    )

    mileage["predicted_price"] = predict(
        model,
        metadata,
        mileage
    )

    scenarios["S1_Mileage_Drift"] = mileage

    # S2: Missing manufacturer information

    missing_make = control.copy()

    selected = rng.choice(
        len(missing_make),
        size=int(len(missing_make) * MISSING_MAKE_RATE),
        replace=False
    )

    missing_make.loc[
        selected,
        "make"
    ] = "__missing__"

    missing_make["predicted_price"] = predict(
        model,
        metadata,
        missing_make
    )

    scenarios["S2_Missing_Manufacturer"] = missing_make

    # S3: Prediction pipeline shift

    prediction_shift = control.copy()

    prediction_shift["predicted_price"] += (
        PREDICTION_SHIFT
    )

    scenarios["S3_Prediction_Shift"] = prediction_shift

    # S4: Synthetic target shift

    target_shift = control.copy()

    target_shift["actual_price"] *= (
        TARGET_MULTIPLIER
    )

    scenarios["S4_Target_Shift"] = target_shift

    return scenarios


# ==========================================
# 6. EVALUATE SCENARIO
# ==========================================

def evaluate_scenario(
    name,
    reference,
    current,
    control_mae
):

    drift = build_drift_report(
        reference,
        current,
        name
    )

    drift = drift.rename(
        columns={"Month": "Scenario"}
    )

    prediction = numerical_drift(
        reference["predicted_price"],
        current["predicted_price"]
    )

    target = numerical_drift(
        reference["actual_price"],
        current["actual_price"]
    )

    performance = evaluate_model(
        current["actual_price"],
        current["predicted_price"]
    )

    mae_change = (
        (performance["MAE"] - control_mae)
        / control_mae
        * 100
    )

    expected_features = {
        "S1_Mileage_Drift": "odometer",
        "S2_Missing_Manufacturer": "make"
    }

    expected_feature = expected_features.get(name)

    expected_psi = np.nan

    if expected_feature is not None:

        expected_psi = drift.loc[
            drift["Feature"] == expected_feature,
            "PSI"
        ].iloc[0]

    elif name == "S3_Prediction_Shift":

        expected_psi = prediction["PSI"]

    elif name == "S4_Target_Shift":

        expected_psi = target["PSI"]

    if name == "S0_Control":

        detection_result = (
            "PASS"
            if (
                (drift["PSI"] < 0.10).all()
                and prediction["PSI"] < 0.10
                and target["PSI"] < 0.10
            )
            else "REVIEW"
        )

    else:

        detection_result = (
            "PASS"
            if expected_psi >= 0.10
            else "REVIEW"
        )

    summary = {
        "Scenario": name,

        "Transactions": len(current),

        "Drifted_Features":
            int((drift["PSI"] >= 0.10).sum()),

        "Highest_Input_PSI":
            drift["PSI"].max(),

        "Most_Drifted_Feature":
            drift.iloc[0]["Feature"],

        "Expected_Signal_PSI":
            expected_psi,

        "Prediction_PSI":
            prediction["PSI"],

        "Prediction_Status":
            get_drift_status(prediction["PSI"]),

        "Target_PSI":
            target["PSI"],

        "Target_Status":
            get_drift_status(target["PSI"]),

        "MAE": performance["MAE"],

        "RMSE": performance["RMSE"],

        "R2": performance["R2"],

        "Mean_Bias": performance["Mean_Bias"],

        "MAE_Change_pct": mae_change,

        "Non_Positive_Predictions":
            int((current["predicted_price"] <= 0).sum()),

        "Detection_Result": detection_result
    }

    return summary, drift


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Controlled Drift Stress Testing")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, metadata = load_model()

    reference, control = prepare_experiment()

    reference["predicted_price"] = predict(
        model,
        metadata,
        reference
    )

    control["predicted_price"] = predict(
        model,
        metadata,
        control
    )

    print("\nReference transactions:", len(reference))

    print("Control transactions:", len(control))

    control_metrics = evaluate_model(
        control["actual_price"],
        control["predicted_price"]
    )

    control_mae = control_metrics["MAE"]

    print("Control MAE:", round(control_mae, 2))

    scenarios = build_scenarios(
        model,
        metadata,
        control
    )

    summaries = []

    drift_details = []

    for name, current in scenarios.items():

        summary, drift = evaluate_scenario(
            name,
            reference,
            current,
            control_mae
        )

        summaries.append(summary)

        drift_details.append(drift)

        print(f"\n========== {name} ==========")

        print(
            "Drifted features:",
            summary["Drifted_Features"]
        )

        print(
            "Most drifted feature:",
            summary["Most_Drifted_Feature"]
        )

        print(
            "Highest input PSI:",
            round(summary["Highest_Input_PSI"], 4)
        )

        print(
            "Prediction PSI:",
            round(summary["Prediction_PSI"], 4)
        )

        print(
            "Target PSI:",
            round(summary["Target_PSI"], 4)
        )

        print(
            "MAE:",
            round(summary["MAE"], 2)
        )

        print(
            "MAE change (%):",
            round(summary["MAE_Change_pct"], 2)
        )

        print(
            "Detection result:",
            summary["Detection_Result"]
        )

    results = pd.DataFrame(summaries)

    details = pd.concat(
        drift_details,
        ignore_index=True
    )

    # Verify isolation of synthetic scenarios

    indexed = results.set_index("Scenario")

    baseline = indexed.loc["S0_Control"]

    output_shift = indexed.loc["S3_Prediction_Shift"]

    target_shift = indexed.loc["S4_Target_Shift"]

    assert np.isclose(
        baseline["Highest_Input_PSI"],
        output_shift["Highest_Input_PSI"]
    )

    assert np.isclose(
        baseline["Highest_Input_PSI"],
        target_shift["Highest_Input_PSI"]
    )

    assert np.isclose(
        baseline["Prediction_PSI"],
        target_shift["Prediction_PSI"]
    )

    assert np.isclose(
        baseline["Target_PSI"],
        output_shift["Target_PSI"]
    )

    print("\nScenario isolation checks: PASSED")

    print("\n========== STRESS TEST SUMMARY ==========")

    print(
        results[
            [
                "Scenario",
                "Drifted_Features",
                "Highest_Input_PSI",
                "Prediction_PSI",
                "Target_PSI",
                "MAE",
                "MAE_Change_pct",
                "Detection_Result"
            ]
        ].round(4).to_string(index=False)
    )

    results.to_csv(
        REPORTS_DIR / "stress_test_results.csv",
        index=False
    )

    details.to_csv(
        REPORTS_DIR / "stress_test_drift_details.csv",
        index=False
    )

    passed = (
        results["Detection_Result"] == "PASS"
    ).sum()

    print(
        f"\nDetection checks passed: "
        f"{passed}/{len(results)}"
    )

    print("\n========== GENERATED REPORTS ==========")

    print("stress_test_results.csv")
    print("stress_test_drift_details.csv")

    print("\nStress testing completed successfully!")


if __name__ == "__main__":

    main()