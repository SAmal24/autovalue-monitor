from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from preprocessing import clean_data

from feature_engineering import (
    create_features,
    temporal_split
)

from baseline import evaluate_model

from monitoring.data_drift import (
    calculate_psi,
    numerical_drift,
    categorical_drift,
    get_drift_status
)

from monitoring.performance import (
    calculate_business_metrics,
    performance_status,
    analyse_geographical_impact
)


# ==========================================
# 1. DATA CLEANING
# ==========================================

def test_invalid_transmission():

    df = pd.DataFrame({
        "year": [2010],
        "make": [" Ford "],
        "model": ["Focus"],
        "trim": ["SE"],
        "body": ["Sedan"],
        "transmission": ["sedan"],
        "vin": ["abc123"],
        "state": ["CA"],
        "condition": [35.0],
        "odometer": [50000.0],
        "color": ["Black"],
        "interior": ["Gray"],
        "seller": ["Dealer"],
        "mmr": [10000.0],
        "sellingprice": [9500.0],
        "saledate": [
            "Thu Jan 15 2015 04:30:00 GMT-0800 (PST)"
        ]
    })

    result = clean_data(df)

    assert len(result) == 1

    assert pd.isna(
        result.loc[0, "transmission"]
    )

    assert result.loc[0, "make"] == "ford"

    assert result.loc[0, "vin"] == "ABC123"


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def test_vehicle_age():

    df = pd.DataFrame({
        "year": [2010, 2016, 2015],

        "sale_date": pd.to_datetime(
            ["2015-01-01"] * 3,
            utc=True
        ),

        "odometer": [50000, 10000, 20000],

        "condition": [30, 40, 35]
    })

    result = create_features(df)

    assert result["vehicle_age"].tolist() == [
        5, 0, 0
    ]

    assert result["is_next_model_year"].tolist() == [
        0, 1, 0
    ]


def test_suspicious_mileage():

    df = pd.DataFrame({
        "year": [2010, 2012],

        "sale_date": pd.to_datetime(
            ["2015-01-01"] * 2,
            utc=True
        ),

        "odometer": [999999.0, 50000.0],

        "condition": [np.nan, 40.0]
    })

    result = create_features(df)

    assert result.loc[0, "odometer_suspect"] == 1

    assert pd.isna(
        result.loc[0, "odometer"]
    )

    assert result.loc[0, "odometer_missing"] == 1

    assert result.loc[0, "condition_missing"] == 1

    assert result.loc[1, "odometer_suspect"] == 0


# ==========================================
# 3. TEMPORAL SPLIT
# ==========================================

def test_temporal_split():

    df = pd.DataFrame({
        "sale_date": pd.to_datetime(
            [
                "2014-01-01",
                "2014-12-01",
                "2015-02-28",
                "2015-03-01",
                "2015-04-01"
            ],
            utc=True
        )
    })

    train, validation, test, historical = (
        temporal_split(df)
    )

    assert len(train) == 2

    assert len(validation) == 1

    assert len(test) == 1

    assert len(historical) == 1

    assert (
        train["sale_date"].max()
        < validation["sale_date"].min()
    )

    assert (
        validation["sale_date"].max()
        < test["sale_date"].min()
    )

    assert (
        len(train)
        + len(validation)
        + len(test)
        + len(historical)
        == len(df)
    )


# ==========================================
# 4. MODEL EVALUATION
# ==========================================

def test_perfect_predictions():

    actual = [10000, 20000, 30000]

    predicted = [10000, 20000, 30000]

    result = evaluate_model(
        actual,
        predicted
    )

    assert result["MAE"] == pytest.approx(0)

    assert result["RMSE"] == pytest.approx(0)

    assert result["R2"] == pytest.approx(1)

    assert result["Mean_Bias"] == pytest.approx(0)


def test_prediction_metrics():

    actual = [100, 200, 300]

    predicted = [110, 180, 330]

    result = evaluate_model(
        actual,
        predicted
    )

    assert result["MAE"] == pytest.approx(20)

    assert result["Median_AE"] == pytest.approx(20)

    assert result["RMSE"] == pytest.approx(
        np.sqrt(1400 / 3)
    )

    assert result["Mean_Bias"] == pytest.approx(
        20 / 3
    )


# ==========================================
# 5. PSI CALCULATION
# ==========================================

def test_identical_distributions():

    reference = [10, 20, 30, 40]

    current = [10, 20, 30, 40]

    psi = calculate_psi(
        reference,
        current
    )

    assert psi == pytest.approx(0)


def test_psi_scale_invariance():

    reference = [10, 20, 30]

    current = [100, 200, 300]

    psi = calculate_psi(
        reference,
        current
    )

    assert psi == pytest.approx(0)


def test_different_distributions():

    reference = [90, 10]

    current = [10, 90]

    psi = calculate_psi(
        reference,
        current
    )

    assert psi > 0.25


def test_zero_frequency():

    reference = [100, 0]

    current = [0, 100]

    psi = calculate_psi(
        reference,
        current
    )

    assert np.isfinite(psi)

    assert psi > 0


# ==========================================
# 6. NUMERICAL DRIFT
# ==========================================

def test_numerical_drift():

    reference = pd.Series(
        np.arange(1000)
    )

    current = reference + 5000

    result = numerical_drift(
        reference,
        current
    )

    assert result["PSI"] >= 0.25

    assert result["KS_Statistic"] == pytest.approx(1)


def test_stable_numerical_distribution():

    reference = pd.Series(
        np.arange(1000)
    )

    current = reference.copy()

    result = numerical_drift(
        reference,
        current
    )

    assert result["PSI"] == pytest.approx(0)

    assert result["KS_Statistic"] == pytest.approx(0)


# ==========================================
# 7. CATEGORICAL DRIFT
# ==========================================

def test_new_categories():

    reference = pd.Series(
        ["ford"] * 100
    )

    current = pd.Series(
        ["toyota"] * 100
    )

    result = categorical_drift(
        reference,
        current
    )

    assert result["PSI"] > 0.25

    assert result["New_Categories"] == 1

    assert result["New_Category_pct"] == pytest.approx(
        100
    )


def test_missing_category_detection():

    reference = pd.Series(
        ["ford"] * 100
    )

    current = pd.Series(
        ["ford"] * 60 + [None] * 40
    )

    result = categorical_drift(
        reference,
        current
    )

    assert result["Current_Missing_pct"] == pytest.approx(
        40
    )

    assert result["PSI"] >= 0.25


# ==========================================
# 8. ALERT ENGINE
# ==========================================

@pytest.mark.parametrize(
    "psi, expected",
    [
        (0.00, "STABLE"),
        (0.09, "STABLE"),
        (0.10, "WARNING"),
        (0.24, "WARNING"),
        (0.25, "CRITICAL"),
        (1.00, "CRITICAL")
    ]
)
def test_drift_status(psi, expected):

    assert get_drift_status(psi) == expected


@pytest.mark.parametrize(
    "change, expected",
    [
        (-20, "STABLE"),
        (0, "STABLE"),
        (10, "STABLE"),
        (15, "WARNING"),
        (25, "WARNING"),
        (35, "HIGH_RISK"),
        (50, "HIGH_RISK"),
        (75, "CRITICAL")
    ]
)
def test_performance_status(change, expected):

    assert performance_status(change) == expected


# ==========================================
# 9. BUSINESS RISK
# ==========================================

def test_business_risk_metrics():

    df = pd.DataFrame({
        "actual_price": [100.0, 200.0],

        "predicted_price": [120.0, 170.0]
    })

    result = calculate_business_metrics(df)

    assert result["Transactions"] == 2

    assert result["Gross_Overestimation_USD"] == pytest.approx(
        20
    )

    assert result["Gross_Underestimation_USD"] == pytest.approx(
        30
    )

    assert result["Net_Bias_USD"] == pytest.approx(
        -10
    )

    assert result["Total_Absolute_Error_USD"] == pytest.approx(
        50
    )

    assert result["MAE_USD"] == pytest.approx(25)

    assert result["WAPE_pct"] == pytest.approx(
        50 / 300 * 100
    )


def test_invalid_prediction_detection():

    df = pd.DataFrame({
        "actual_price": [100, 200, 300],

        "predicted_price": [-10, 0, 350]
    })

    result = calculate_business_metrics(df)

    assert result["Non_Positive_Predictions"] == 2

    assert result["Non_Positive_Rate_pct"] == pytest.approx(
        200 / 3
    )


# ==========================================
# 10. GEOGRAPHICAL DECOMPOSITION
# ==========================================

def test_geographical_composition_effect():

    reference = pd.DataFrame({
        "state": ["ca", "ca", "ca", "fl"],

        "absolute_error": [
            1000, 1000, 1000, 3000
        ]
    })

    current = pd.DataFrame({
        "state": ["ca", "fl", "fl", "fl"],

        "absolute_error": [
            1000, 3000, 3000, 3000
        ]
    })

    details, summary = (
        analyse_geographical_impact(
            reference,
            current
        )
    )

    assert summary["MAE_Change_USD"] == pytest.approx(
        1000
    )

    assert summary["Composition_Effect_USD"] == pytest.approx(
        1000
    )

    assert summary["Within_Group_Effect_USD"] == pytest.approx(
        0
    )

    assert summary["Support_Change_USD"] == pytest.approx(
        0
    )


def test_geographical_support_change():

    reference = pd.DataFrame({
        "state": ["ca", "fl"],

        "absolute_error": [1000, 2000]
    })

    current = pd.DataFrame({
        "state": ["ca", "tx"],

        "absolute_error": [1200, 3000]
    })

    details, summary = (
        analyse_geographical_impact(
            reference,
            current
        )
    )

    reconstructed = (
        summary["Composition_Effect_USD"]
        + summary["Within_Group_Effect_USD"]
        + summary["Support_Change_USD"]
    )

    assert reconstructed == pytest.approx(
        summary["MAE_Change_USD"]
    )


# ==========================================
# 11. INTEGRATION TESTING
# ==========================================

REPORTS = ROOT / "reports"


def read_report(name):

    path = REPORTS / name

    if not path.exists():
        pytest.skip(
            f"Report not generated: {name}"
        )

    return pd.read_csv(path)


def test_evaluation_report_consistency():

    df = read_report(
        "final_evaluation.csv"
    )

    assert set(df["Dataset"]) == {
        "Validation", "Test"
    }

    assert (df["MAE"] >= 0).all()

    assert (df["RMSE"] >= df["MAE"]).all()

    assert (df["Transactions"] > 0).all()


def test_drift_report_consistency():

    df = read_report(
        "drift_summary.csv"
    )

    total = (
        df["Stable_Features"]
        + df["Warning_Features"]
        + df["Critical_Features"]
    )

    assert (
        total == df["Features_Monitored"]
    ).all()

    expected_pct = (
        (
            df["Warning_Features"]
            + df["Critical_Features"]
        )
        / df["Features_Monitored"]
        * 100
    )

    np.testing.assert_allclose(
        df["Drifted_Features_pct"],
        expected_pct
    )


def test_geographical_report_consistency():

    df = read_report(
        "state_impact_summary.csv"
    )

    reconstructed = (
        df["Composition_Effect_USD"]
        + df["Within_Group_Effect_USD"]
        + df["Support_Change_USD"]
    )

    np.testing.assert_allclose(
        reconstructed,
        df["MAE_Change_USD"]
    )


def test_stress_scenario_isolation():

    df = read_report(
        "stress_test_results.csv"
    ).set_index("Scenario")

    control = df.loc["S0_Control"]

    prediction_shift = df.loc[
        "S3_Prediction_Shift"
    ]

    target_shift = df.loc[
        "S4_Target_Shift"
    ]

    assert prediction_shift[
        "Highest_Input_PSI"
    ] == pytest.approx(
        control["Highest_Input_PSI"]
    )

    assert target_shift[
        "Highest_Input_PSI"
    ] == pytest.approx(
        control["Highest_Input_PSI"]
    )

    assert target_shift[
        "Prediction_PSI"
    ] == pytest.approx(
        control["Prediction_PSI"]
    )

    assert prediction_shift[
        "Target_PSI"
    ] == pytest.approx(
        control["Target_PSI"]
    )


def test_business_report_accounting():

    df = read_report(
        "business_risk.csv"
    )

    np.testing.assert_allclose(
        df["Gross_Overestimation_USD"]
        - df["Gross_Underestimation_USD"],
        df["Net_Bias_USD"]
    )

    np.testing.assert_allclose(
        df["Gross_Overestimation_USD"]
        + df["Gross_Underestimation_USD"],
        df["Total_Absolute_Error_USD"]
    )