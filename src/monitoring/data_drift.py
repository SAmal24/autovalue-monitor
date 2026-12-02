from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed"
REPORTS_DIR = ROOT / "reports"

INPUT_PATH = DATA_DIR / "monitoring_predictions.csv"

EPSILON = 1e-6

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25

TOP_CATEGORIES = 20

MISSING_CATEGORY = "__missing__"


NUMERICAL_FEATURES = [
    "vehicle_age",
    "condition",
    "odometer"
]

BINARY_FEATURES = [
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
# 2. POPULATION STABILITY INDEX
# ==========================================

def calculate_psi(reference_counts, current_counts):

    reference_counts = np.asarray(
        reference_counts,
        dtype=float
    )

    current_counts = np.asarray(
        current_counts,
        dtype=float
    )

    reference_proportions = (
        reference_counts / reference_counts.sum()
    )

    current_proportions = (
        current_counts / current_counts.sum()
    )

    # Prevent division by zero

    reference_proportions = np.clip(
        reference_proportions,
        EPSILON,
        None
    )

    current_proportions = np.clip(
        current_proportions,
        EPSILON,
        None
    )

    reference_proportions /= (
        reference_proportions.sum()
    )

    current_proportions /= (
        current_proportions.sum()
    )

    psi = np.sum(
        (
            current_proportions
            - reference_proportions
        )
        * np.log(
            current_proportions
            / reference_proportions
        )
    )

    return float(psi)


# ==========================================
# 3. DRIFT STATUS
# ==========================================

def get_drift_status(psi):

    if psi >= PSI_CRITICAL:
        return "CRITICAL"

    if psi >= PSI_WARNING:
        return "WARNING"

    return "STABLE"


# ==========================================
# 4. NUMERICAL DRIFT
# ==========================================

def numerical_drift(reference, current):

    reference = pd.to_numeric(
        reference,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    current = pd.to_numeric(
        current,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    reference_valid = reference.dropna()

    current_valid = current.dropna()

    # Build bins only from the reference data

    if reference_valid.nunique() > 1:

        quantiles = np.unique(
            np.quantile(
                reference_valid,
                np.linspace(0, 1, 11)[1:-1]
            )
        )

        bins = np.concatenate([
            [-np.inf],
            quantiles,
            [np.inf]
        ])

    elif len(reference_valid) > 0:

        value = float(reference_valid.iloc[0])

        bins = np.array([
            -np.inf,
            value,
            np.nextafter(value, np.inf),
            np.inf
        ])

    else:

        bins = np.array([
            -np.inf,
            np.inf
        ])

    reference_counts, _ = np.histogram(
        reference_valid,
        bins=bins
    )

    current_counts, _ = np.histogram(
        current_valid,
        bins=bins
    )

    # Add an explicit missing-value bin

    reference_counts = np.append(
        reference_counts,
        reference.isna().sum()
    )

    current_counts = np.append(
        current_counts,
        current.isna().sum()
    )

    psi = calculate_psi(
        reference_counts,
        current_counts
    )

    # Kolmogorov-Smirnov test

    if (
        len(reference_valid) > 0
        and len(current_valid) > 0
    ):

        ks_result = ks_2samp(
            reference_valid,
            current_valid,
            method="asymp"
        )

        ks_statistic = float(ks_result.statistic)

        ks_pvalue = float(ks_result.pvalue)

    else:

        ks_statistic = np.nan

        ks_pvalue = np.nan

    return {
        "PSI": psi,

        "KS_Statistic": ks_statistic,

        "KS_PValue": ks_pvalue,

        "Reference_Mean": reference_valid.mean(),

        "Current_Mean": current_valid.mean(),

        "Reference_Median": reference_valid.median(),

        "Current_Median": current_valid.median(),

        "Reference_Missing_pct":
            reference.isna().mean() * 100,

        "Current_Missing_pct":
            current.isna().mean() * 100
    }


# ==========================================
# 5. CATEGORICAL DRIFT
# ==========================================

def categorical_drift(reference, current):

    reference = (
        reference.astype("string")
        .fillna(MISSING_CATEGORY)
        .replace("", MISSING_CATEGORY)
    )

    current = (
        current.astype("string")
        .fillna(MISSING_CATEGORY)
        .replace("", MISSING_CATEGORY)
    )

    reference_nonmissing = reference[
        reference != MISSING_CATEGORY
    ]

    known_categories = set(
        reference_nonmissing.unique()
    )

    top_categories = (
        reference_nonmissing
        .value_counts()
        .head(TOP_CATEGORIES)
        .index
        .tolist()
    )

    # Use reference categories only

    def group_category(value):

        if value == MISSING_CATEGORY:
            return "__missing__"

        if value in top_categories:
            return "value:" + str(value)

        if value in known_categories:
            return "__other_known__"

        return "__unseen__"

    reference_grouped = reference.map(
        group_category
    )

    current_grouped = current.map(
        group_category
    )

    categories = (
        ["value:" + str(v) for v in top_categories]
        + [
            "__missing__",
            "__other_known__",
            "__unseen__"
        ]
    )

    reference_counts = (
        reference_grouped
        .value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    current_counts = (
        current_grouped
        .value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    psi = calculate_psi(
        reference_counts,
        current_counts
    )

    new_categories = (
        set(current.unique())
        - known_categories
        - {MISSING_CATEGORY}
    )

    return {
        "PSI": psi,

        "KS_Statistic": np.nan,

        "KS_PValue": np.nan,

        "Reference_Missing_pct":
            (reference == MISSING_CATEGORY).mean() * 100,

        "Current_Missing_pct":
            (current == MISSING_CATEGORY).mean() * 100,

        "Reference_Categories":
            len(known_categories),

        "Current_Categories":
            current[current != MISSING_CATEGORY].nunique(),

        "New_Categories":
            len(new_categories),

        "New_Category_pct":
            (current_grouped == "__unseen__").mean() * 100
    }


# ==========================================
# 6. BUILD DRIFT REPORT
# ==========================================

def build_drift_report(reference, current, month):

    rows = []

    for feature in NUMERICAL_FEATURES:

        metrics = numerical_drift(
            reference[feature],
            current[feature]
        )

        metrics["Month"] = month

        metrics["Feature"] = feature

        metrics["Feature_Type"] = "Numerical"

        rows.append(metrics)

    for feature in CATEGORICAL_FEATURES + BINARY_FEATURES:

        metrics = categorical_drift(
            reference[feature],
            current[feature]
        )

        metrics["Month"] = month

        metrics["Feature"] = feature

        metrics["Feature_Type"] = (
            "Binary"
            if feature in BINARY_FEATURES
            else "Categorical"
        )

        rows.append(metrics)

    report = pd.DataFrame(rows)

    report["Reference_Transactions"] = len(reference)

    report["Current_Transactions"] = len(current)

    report["Missing_Change_pp"] = (
        report["Current_Missing_pct"]
        - report["Reference_Missing_pct"]
    )

    report["Drift_Status"] = (
        report["PSI"].apply(get_drift_status)
    )

    return report.sort_values(
        "PSI",
        ascending=False
    )


# ==========================================
# 7. PREDICTION AND TARGET DRIFT
# ==========================================

def prediction_drift_report(reference, current, month):

    rows = []

    for variable in [
        "predicted_price",
        "actual_price"
    ]:

        metrics = numerical_drift(
            reference[variable],
            current[variable]
        )

        metrics["Month"] = month

        metrics["Variable"] = variable

        metrics["Drift_Status"] = (
            get_drift_status(metrics["PSI"])
        )

        metrics["Mean_Change_pct"] = (
            (
                metrics["Current_Mean"]
                - metrics["Reference_Mean"]
            )
            / metrics["Reference_Mean"]
            * 100
        )

        metrics["Reference_Transactions"] = len(reference)

        metrics["Current_Transactions"] = len(current)

        metrics["Non_Positive_Rate_pct"] = (
            (current[variable] <= 0).mean() * 100
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ==========================================
# 8. MAIN MONITORING PIPELINE
# ==========================================

def main():

    print("========== AUTOVALUE MONITOR ==========")

    print("Data and Prediction Drift Detection")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(INPUT_PATH)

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

    print(
        "Reference months:",
        reference["month"].unique()
    )

    drift_reports = []

    prediction_reports = []

    summary_rows = []

    for month, current in production.groupby(
        "month",
        sort=True
    ):

        print(f"\n========== {month} ==========")

        print("Transactions:", len(current))

        # Input data drift

        drift = build_drift_report(
            reference,
            current,
            month
        )

        drift_reports.append(drift)

        print("\nTOP 10 DATA DRIFT FEATURES")

        print(
            drift[
                [
                    "Feature",
                    "Feature_Type",
                    "PSI",
                    "KS_Statistic",
                    "Drift_Status"
                ]
            ]
            .head(10)
            .round(4)
            .to_string(index=False)
        )

        # Prediction and target drift

        predictions = prediction_drift_report(
            reference,
            current,
            month
        )

        prediction_reports.append(predictions)

        print("\nPREDICTION AND TARGET DRIFT")

        print(
            predictions[
                [
                    "Variable",
                    "PSI",
                    "KS_Statistic",
                    "Mean_Change_pct",
                    "Drift_Status"
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

        summary_rows.append({
            "Month": month,

            "Transactions": len(current),

            "Features_Monitored": len(drift),

            "Stable_Features":
                (drift["Drift_Status"] == "STABLE").sum(),

            "Warning_Features":
                (drift["Drift_Status"] == "WARNING").sum(),

            "Critical_Features":
                (drift["Drift_Status"] == "CRITICAL").sum(),

            "Drifted_Features_pct":
                (drift["PSI"] >= PSI_WARNING).mean() * 100,

            "Highest_PSI": drift["PSI"].max(),

            "Most_Drifted_Feature":
                drift.iloc[0]["Feature"]
        })

    # ======================================
    # 9. CONSOLIDATE REPORTS
    # ======================================

    final_drift = pd.concat(
        drift_reports,
        ignore_index=True
    )

    final_prediction_drift = pd.concat(
        prediction_reports,
        ignore_index=True
    )

    summary = pd.DataFrame(summary_rows)

    final_drift.to_csv(
        REPORTS_DIR / "data_drift.csv",
        index=False
    )

    final_prediction_drift.to_csv(
        REPORTS_DIR / "prediction_drift.csv",
        index=False
    )

    summary.to_csv(
        REPORTS_DIR / "drift_summary.csv",
        index=False
    )

    print("\n========== MONTHLY DRIFT SUMMARY ==========")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n========== GENERATED REPORTS ==========")

    print("data_drift.csv")

    print("prediction_drift.csv")

    print("drift_summary.csv")

    print("\nDrift detection completed successfully!")


if __name__ == "__main__":

    main()
    