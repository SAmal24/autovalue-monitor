from pathlib import Path
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parent

REPORTS = ROOT / "reports"
DEMO_REPORTS = ROOT / "demo_reports"

DEMO_REPORTS.mkdir(exist_ok=True)

# 1. Export aggregated reports

files = [
    "final_evaluation.csv",
    "alerts.csv",
    "business_risk.csv",
    "model_comparison.csv",
    "monthly_performance.csv",
    "manufacturer_performance.csv",
    "vehicle_segment_performance.csv",
    "data_drift.csv",
    "prediction_drift.csv",
    "state_impact_summary.csv",
    "stress_test_results.csv",
    "stress_test_drift_details.csv",
    "catboost_full_importance.csv"
]

for filename in files:
    shutil.copy2(
        REPORTS / filename,
        DEMO_REPORTS / filename
    )
    print("Exported:", filename)

# Exclude small geographical groups

states = pd.read_csv(REPORTS / "state_impact.csv")

states = states[
    (states["Reference_Count"] >= 100)
    & (states["Current_Count"] >= 100)
]

states.to_csv(
    DEMO_REPORTS / "state_impact.csv",
    index=False
)

# 2. Create public dashboard

source = (
    ROOT / "dashboard/app.py"
).read_text(encoding="utf-8")

source = source.replace(
    'REPORTS = ROOT / "reports"',
    'REPORTS = ROOT / "demo_reports"'
)

# 3. Replace individual feature distributions

start = source.index(
    '    st.subheader("Distribution Analysis")'
)

end = source.index(
    "\n\n# ==================================================",
    start
)

source = source[:start] + '''
    st.subheader("Aggregated Distribution Analysis")

    feature = st.selectbox(
        "Select a feature",
        selected["Feature"].tolist()
    )

    row = selected[
        selected["Feature"] == feature
    ].iloc[0]

    if row["Feature_Type"] == "Numerical":

        summary = pd.DataFrame({
            "Statistic": ["Mean", "Median"],
            "Reference": [
                row["Reference_Mean"],
                row["Reference_Median"]
            ],
            "Current": [
                row["Current_Mean"],
                row["Current_Median"]
            ]
        })

        chart(
            px.bar(
                summary,
                x="Statistic",
                y=["Reference", "Current"],
                barmode="group",
                title="Reference vs Current Statistics"
            )
        )

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Reference Missing Rate",
            f"{row['Reference_Missing_pct']:.2f}%"
        )

        c2.metric(
            "Current Missing Rate",
            f"{row['Current_Missing_pct']:.2f}%"
        )

        c3.metric(
            "Unseen Category Rate",
            f"{row['New_Category_pct']:.2f}%"
        )

    st.caption(
        "Public demo: aggregated statistics only. "
        "Individual records are not redistributed."
    )

''' + source[end:]

# 4. Replace individual price distributions

page_start = source.index(
    'elif page == "Prediction Drift":'
)

start = source.index(
    '    predictions = read(',
    page_start
)

end = source.index(
    '    st.info(',
    start
)

source = source[:start] + '''
    row = drift[
        (drift["Month"] == month)
        & (drift["Variable"] == variable)
    ].iloc[0]

    summary = pd.DataFrame({
        "Statistic": ["Mean", "Median"],
        "Reference": [
            row["Reference_Mean"],
            row["Reference_Median"]
        ],
        "Current": [
            row["Current_Mean"],
            row["Current_Median"]
        ]
    })

    chart(
        px.bar(
            summary,
            x="Statistic",
            y=["Reference", "Current"],
            barmode="group",
            title="Aggregated Price Comparison (USD)"
        )
    )

''' + source[end:]

# 5. Public demo information

source = source.replace(
    '\\nTHE_UNUSED_PLACEHOLDER',
    ''
)

source = source.replace(
    '\nst.title("AutoValue Monitor")',
    '''
st.title("AutoValue Monitor")

st.info(
    "Public portfolio demonstration | Historical data "
    "from 2014-2015 | Aggregated analytical results only"
)
''',
    1
)

source = source.replace(
    "The detailed table retains all groups.",
    "Public geographical reports exclude small groups."
)

# 6. Validate and save

assert 'monitoring_predictions.csv' not in source

compile(source, "dashboard/demo.py", "exec")

(ROOT / "dashboard/demo.py").write_text(
    source,
    encoding="utf-8"
)

# 7. Lightweight deployment dependencies

shutil.copy2(
    ROOT / "requirements-dashboard.txt",
    ROOT / "dashboard/requirements.txt"
)

print("\nPublic demo prepared successfully!")
print("Dashboard: dashboard/demo.py")
print("Aggregated reports: demo_reports/")
print("Python syntax: VALID")