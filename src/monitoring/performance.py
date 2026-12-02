from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed"
REPORTS_DIR = ROOT / "reports"

MIN_MONTHLY_VOLUME = 5000

SEVERITY = {
    "STABLE": 0,
    "WARNING": 1,
    "HIGH_RISK": 2,
    "CRITICAL": 3
}


# ==========================================
# 2. BUSINESS RISK METRICS
# ==========================================

def calculate_business_metrics(df):

    actual = df["actual_price"]
    predicted = df["predicted_price"]

    errors = predicted - actual

    overestimation = errors.clip(lower=0)

    underestimation = (-errors).clip(lower=0)

    absolute_errors = errors.abs()

    actual_total = actual.sum()

    return {
        "Transactions": len(df),

        "Actual_Value_USD": actual_total,

        "Predicted_Value_USD": predicted.sum(),

        "Gross_Overestimation_USD":
            overestimation.sum(),

        "Gross_Underestimation_USD":
            underestimation.sum(),

        "Net_Bias_USD": errors.sum(),

        "Total_Absolute_Error_USD":
            absolute_errors.sum(),

        "Mean_Bias_USD": errors.mean(),

        "MAE_USD": absolute_errors.mean(),

        "WAPE_pct":
            absolute_errors.sum() / actual_total * 100
            if actual_total > 0 else np.nan,

        "Overestimation_Rate_pct":
            (errors > 0).mean() * 100,

        "Underestimation_Rate_pct":
            (errors < 0).mean() * 100,

        "Non_Positive_Predictions":
            int((predicted <= 0).sum()),

        "Non_Positive_Rate_pct":
            (predicted <= 0).mean() * 100
    }


# ==========================================
# 3. MONTHLY BUSINESS RISK
# ==========================================

def build_business_report(df):

    rows = []

    for month, group in df.groupby(
        "month",
        sort=True
    ):

        metrics = calculate_business_metrics(group)

        metrics["Month"] = month

        metrics["Low_Volume"] = (
            len(group) < MIN_MONTHLY_VOLUME
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ==========================================
# 4. PERFORMANCE ALERT
# ==========================================

def performance_status(mae_change):

    if mae_change > 50:
        return "CRITICAL"

    if mae_change > 25:
        return "HIGH_RISK"

    if mae_change > 10:
        return "WARNING"

    return "STABLE"


def data_status(row):

    if row["Critical_Features"] > 0:
        return "CRITICAL"

    if row["Warning_Features"] > 0:
        return "WARNING"

    return "STABLE"


# ==========================================
# 5. GLOBAL ALERT ENGINE
# ==========================================

def build_alert_report(business_report):

    monthly = pd.read_csv(
        REPORTS_DIR / "monthly_performance.csv"
    )

    drift = pd.read_csv(
        REPORTS_DIR / "drift_summary.csv"
    )

    prediction = pd.read_csv(
        REPORTS_DIR / "prediction_drift.csv"
    )

    prediction_status = prediction.pivot(
        index="Month",
        columns="Variable",
        values="Drift_Status"
    ).reset_index()

    prediction_status = prediction_status.rename(
        columns={
            "predicted_price":
                "Prediction_Drift_Status",

            "actual_price":
                "Target_Drift_Status"
        }
    )

    alerts = monthly.merge(
        drift.drop(columns=["Transactions"]),
        on="Month",
        validate="one_to_one"
    )

    alerts = alerts.merge(
        prediction_status,
        on="Month",
        validate="one_to_one"
    )

    alerts = alerts.merge(
        business_report[
            [
                "Month",
                "WAPE_pct",
                "Low_Volume",
                "Gross_Overestimation_USD",
                "Gross_Underestimation_USD",
                "Non_Positive_Predictions"
            ]
        ],
        on="Month",
        validate="one_to_one"
    )

    assert len(alerts) == len(monthly)

    alerts["Performance_Status"] = (
        alerts["MAE_Change_pct"]
        .apply(performance_status)
    )

    alerts["Data_Drift_Status"] = alerts.apply(
        data_status,
        axis=1
    )

    status_columns = [
        "Performance_Status",
        "Data_Drift_Status",
        "Prediction_Drift_Status",
        "Target_Drift_Status"
    ]

    def global_status(row):

        return max(
            [row[column] for column in status_columns],
            key=lambda status: SEVERITY[status]
        )

    alerts["Global_Status"] = alerts.apply(
        global_status,
        axis=1
    )

    alerts["Prediction_Quality_Flag"] = (
        alerts["Non_Positive_Predictions"] > 0
    )

    recommendations = {
        "STABLE":
            "Continue routine monitoring.",

        "WARNING":
            "Investigate drift and segment performance.",

        "HIGH_RISK":
            "Perform detailed model stability assessment.",

        "CRITICAL":
            "Prioritize investigation before continued use."
    }

    alerts["Recommendation"] = (
        alerts["Global_Status"]
        .map(recommendations)
    )

    return alerts


# ==========================================
# 6. GEOGRAPHICAL PERFORMANCE ANALYSIS
# ==========================================

def state_statistics(df, prefix):

    result = (
        df.groupby("state", dropna=False)
        .agg(
            Count=("absolute_error", "size"),
            MAE=("absolute_error", "mean")
        )
    )

    result["Weight"] = (
        result["Count"] / len(df)
    )

    return result.add_prefix(prefix)


def analyse_geographical_impact(reference, current):

    ref_stats = state_statistics(
        reference,
        "Reference_"
    )

    current_stats = state_statistics(
        current,
        "Current_"
    )

    analysis = ref_stats.join(
        current_stats,
        how="outer"
    )

    for column in [
        "Reference_Count",
        "Current_Count",
        "Reference_Weight",
        "Current_Weight"
    ]:

        analysis[column] = (
            analysis[column].fillna(0)
        )

    p = analysis["Reference_Weight"]
    q = analysis["Current_Weight"]

    ref_mae = analysis["Reference_MAE"]
    current_mae = analysis["Current_MAE"]

    common = (
        (analysis["Reference_Count"] > 0)
        & (analysis["Current_Count"] > 0)
    )

    new = (
        (analysis["Reference_Count"] == 0)
        & (analysis["Current_Count"] > 0)
    )

    disappeared = (
        (analysis["Reference_Count"] > 0)
        & (analysis["Current_Count"] == 0)
    )

    # Change caused by different group weights

    analysis["Composition_Effect_USD"] = np.where(
        common,
        (q - p) * ref_mae,
        0.0
    )

    # Change in errors within common groups

    analysis["Within_Group_Effect_USD"] = np.where(
        common,
        q * (current_mae - ref_mae),
        0.0
    )

    # Contribution of new and disappeared groups

    analysis["Support_Change_USD"] = (
        np.where(new, q * current_mae, 0.0)
        - np.where(disappeared, p * ref_mae, 0.0)
    )

    analysis["Total_Contribution_USD"] = (
        analysis["Composition_Effect_USD"]
        + analysis["Within_Group_Effect_USD"]
        + analysis["Support_Change_USD"]
    )

    analysis["Low_Group_Volume"] = (
        (analysis["Reference_Count"] < 100)
        | (analysis["Current_Count"] < 100)
    )

    observed_change = (
        current["absolute_error"].mean()
        - reference["absolute_error"].mean()
    )

    reconstructed_change = (
        analysis["Total_Contribution_USD"].sum()
    )

    assert np.isclose(
        observed_change,
        reconstructed_change
    )

    summary = {
        "MAE_Change_USD": observed_change,

        "Composition_Effect_USD":
            analysis["Composition_Effect_USD"].sum(),

        "Within_Group_Effect_USD":
            analysis["Within_Group_Effect_USD"].sum(),

        "Support_Change_USD":
            analysis["Support_Change_USD"].sum(),

        "Common_Group_Coverage_pct":
            q[common].sum() * 100
    }

    return analysis.reset_index(), summary


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Business Risk and Alert Engine")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        DATA_DIR / "monitoring_predictions.csv"
    )

    df["state"] = (
        df["state"]
        .astype("string")
        .fillna("__missing__")
    )

    df["absolute_error"] = (
        df["predicted_price"]
        - df["actual_price"]
    ).abs()

    reference = df[
        df["dataset"] == "validation"
    ].copy()

    production = df[
        df["dataset"] == "test"
    ].copy()

    assert not reference.empty
    assert not production.empty

    print("\nReference transactions:", len(reference))

    print("Production transactions:", len(production))

    # Business risk

    business = build_business_report(df)

    print("\n========== MONTHLY BUSINESS RISK ==========")

    print(
        business[
            [
                "Month",
                "Transactions",
                "MAE_USD",
                "WAPE_pct",
                "Mean_Bias_USD",
                "Gross_Overestimation_USD",
                "Non_Positive_Predictions"
            ]
        ].round(2).to_string(index=False)
    )

    business.to_csv(
        REPORTS_DIR / "business_risk.csv",
        index=False
    )

    # Global alerts

    alerts = build_alert_report(business)

    print("\n========== GLOBAL ALERTS ==========")

    print(
        alerts[
            [
                "Month",
                "MAE_Change_pct",
                "Performance_Status",
                "Data_Drift_Status",
                "Prediction_Drift_Status",
                "Global_Status",
                "Low_Volume"
            ]
        ].round(2).to_string(index=False)
    )

    alerts.to_csv(
        REPORTS_DIR / "alerts.csv",
        index=False
    )

    # Geographical investigation

    state_reports = []

    state_summaries = []

    for month, current in production.groupby(
        "month",
        sort=True
    ):

        detail, summary = analyse_geographical_impact(
            reference,
            current
        )

        detail["Month"] = month

        summary["Month"] = month

        state_reports.append(detail)

        state_summaries.append(summary)

    state_details = pd.concat(
        state_reports,
        ignore_index=True
    )

    geographical_summary = pd.DataFrame(
        state_summaries
    )

    print("\n========== GEOGRAPHICAL IMPACT ==========")

    print(
        geographical_summary
        .round(2)
        .to_string(index=False)
    )

    state_details.to_csv(
        REPORTS_DIR / "state_impact.csv",
        index=False
    )

    geographical_summary.to_csv(
        REPORTS_DIR / "state_impact_summary.csv",
        index=False
    )

    # Final output

    print("\n========== GENERATED REPORTS ==========")

    print("business_risk.csv")
    print("alerts.csv")
    print("state_impact.csv")
    print("state_impact_summary.csv")

    print("\nBusiness risk monitoring completed successfully!")


if __name__ == "__main__":

    main()