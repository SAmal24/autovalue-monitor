from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "demo_reports"
DATA = ROOT / "data" / "processed"

st.set_page_config(
    page_title="AutoValue Monitor",
    page_icon="📊",
    layout="wide"
)

COLORS = {
    "STABLE": "#10B981",
    "WARNING": "#F59E0B",
    "HIGH_RISK": "#F97316",
    "CRITICAL": "#EF4444",
    "PASS": "#10B981",
    "REVIEW": "#F59E0B"
}


st.markdown("""
<style>

.stApp {
    background-color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1650px;
}

[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #334155;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px;
    min-height: 130px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetricValue"] {
    color: #0F172A;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 500;
}

[data-testid="stPlotlyChart"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

h1 {
    color: #0F172A;
    font-weight: 800;
    letter-spacing: -1px;
}

h2, h3 {
    color: #1E293B;
}

.stDownloadButton button {
    border-radius: 8px;
    color: #2563EB;
    border: 1px solid #BFDBFE;
    background-color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)



@st.cache_data(show_spinner=False)
def load_csv(path, modified):
    return pd.read_csv(path)


def read(name, folder=REPORTS):
    path = folder / name

    if not path.exists():
        st.error(f"Missing file: {path}")
        st.stop()

    return load_csv(str(path), path.stat().st_mtime)


def readable_label(name):
    labels = {
        "MAE_USD": "Mean absolute error (USD)",
        "MAE": "Mean absolute error (USD)",
        "RMSE": "Root mean squared error (USD)",
        "R2": "R²",
        "WAPE_pct": "WAPE (%)",
        "PSI": "Population Stability Index",
        "Mean_Bias": "Mean bias (USD)",
        "Mean_Bias_USD": "Mean bias (USD)",
        "MAE_Change_pct": "MAE change (%)",
        "Mean_Change_pct": "Mean price change (%)",
        "Non_Positive_Rate_pct": "Invalid predictions (%)",
        "predicted_price": "Predicted price (USD)",
        "actual_price": "Actual price (USD)",
        "vehicle_age": "Vehicle age (years)",
        "odometer": "Mileage (miles)",
        "Current_MAE": "Current MAE (USD)",
        "Current_Count": "Transactions",
        "Composition_Effect_USD": "Composition effect",
        "Within_Group_Effect_USD": "Within-group effect",
        "Support_Change_USD": "Support change",
        "Gross_Overestimation_USD": "Gross overestimation",
        "Gross_Underestimation_USD": "Gross underestimation",
        "Highest_Input_PSI": "Maximum input PSI",
        "Prediction_PSI": "Prediction PSI",
        "Target_PSI": "Target PSI",
        "Global_Status": "Alert severity",
        "Drift_Status": "Drift status",
        "Detection_Result": "Detection result",
        "variable": "Indicator",
        "value": "Value"
    }

    return labels.get(name, name)


def chart(fig):

    is_map = any(
        trace.type == "choropleth"
        for trace in fig.data
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=25, r=25, t=65, b=30),
        height=540 if is_map else 420,
        font=dict(
            family="Arial",
            size=13,
            color="#334155"
        ),
        title_font=dict(
            size=19,
            color="#0F172A"
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0)"
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            font_color="#FFFFFF"
        )
    )

    for trace in fig.data:
        if trace.name:
            trace.name = readable_label(trace.name)

    for axis in ["xaxis", "yaxis"]:
        config = getattr(fig.layout, axis, None)

        if config is not None and config.title.text:
            config.title.text = readable_label(
                config.title.text
            )

    if fig.layout.legend.title.text:
        fig.layout.legend.title.text = readable_label(
            fig.layout.legend.title.text
        )

    fig.update_xaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1"
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1"
    )

    st.plotly_chart(
        fig,
        theme=None,
        width="stretch"
    )


def table(df, filename):

    display = df.copy().round(4)

    status_columns = [
        column
        for column in display.columns
        if (
            column.endswith("_Status")
            or column == "Detection_Result"
        )
    ]

    def status_style(value):

        styles = {
            "CRITICAL": (
                "background-color: #FEE2E2;"
                "color: #991B1B;"
            ),
            "HIGH_RISK": (
                "background-color: #FFEDD5;"
                "color: #9A3412;"
            ),
            "WARNING": (
                "background-color: #FEF3C7;"
                "color: #92400E;"
            ),
            "REVIEW": (
                "background-color: #FEF3C7;"
                "color: #92400E;"
            ),
            "STABLE": (
                "background-color: #D1FAE5;"
                "color: #065F46;"
            ),
            "PASS": (
                "background-color: #D1FAE5;"
                "color: #065F46;"
            )
        }

        return styles.get(
            str(value), ""
        ) + "font-weight: 600;"

    labels = {
        column: readable_label(column).replace("_", " ")
        for column in display.columns
    }

    display = display.rename(columns=labels)

    styled = display.style

    if status_columns:
        styled = styled.apply(
            lambda column: column.map(status_style),
            subset=[
                labels[column]
                for column in status_columns
            ]
        )

    st.dataframe(
        styled,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download report (CSV)",
        df.to_csv(index=False),
        file_name=filename,
        mime="text/csv",
        key=filename
    )



NAV_ICONS = {
    "Executive Overview": "◉",
    "Model Performance": "↗",
    "Data Drift": "▦",
    "Prediction Drift": "≈",
    "Business Risk": "◇",
    "Geographical Analysis": "◎",
    "Stress Testing": "⚡",
    "Model Information": "ⓘ"
}

px.defaults.color_discrete_sequence = [
    "#2563EB",
    "#0891B2",
    "#7C3AED",
    "#D97706",
    "#64748B"
]


with st.sidebar:
    st.title("AutoValue Monitor")

    st.caption("MODEL INTELLIGENCE / RISK ANALYTICS")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Executive Overview",
            "Model Performance",
            "Data Drift",
            "Prediction Drift",
            "Business Risk",
            "Geographical Analysis",
            "Stress Testing",
            "Model Information"
        ],
        format_func=lambda value: (
            f"{NAV_ICONS[value]}  {value}"
        )
    )

    st.divider()

    st.markdown("**Model:** CatBoost Full")
    st.markdown("**Reference:** March 2015")
    st.markdown("**Monitoring:** April - July 2015")
    st.markdown("**Currency:** USD")

    st.caption("Independent Data Science portfolio project")


st.title("AutoValue Monitor")

st.info(
    "Public portfolio demonstration | Historical data "
    "from 2014-2015 | Aggregated analytical results only"
)


st.caption(
    "Automotive resale value prediction | "
    "Model stability | Drift detection | Risk monitoring"
)

st.divider()


# ==================================================
# EXECUTIVE OVERVIEW
# ==================================================

if page == "Executive Overview":

    st.header("Executive Overview")

    evaluation = read("final_evaluation.csv")
    alerts = read("alerts.csv")
    risk = read("business_risk.csv")

    test = evaluation[evaluation["Dataset"] == "Test"].iloc[0]

    reference = evaluation[
        evaluation["Dataset"] == "Validation"
    ].iloc[0]

    change = (
        (test["MAE"] / reference["MAE"]) - 1
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test Transactions",
        f"{int(test['Transactions']):,}"
    )

    c2.metric(
        "Test MAE",
        f"${test['MAE']:,.2f}",
        f"{change:+.2f}%",
        delta_color="inverse"
    )

    c3.metric(
        "Test R²",
        f"{test['R2']:.2%}"
    )

    c4.metric(
        "Critical Months",
        int((alerts["Global_Status"] == "CRITICAL").sum())
    )

    st.subheader("Monitoring Alerts")

    table(
        alerts[
            [
                "Month",
                "Transactions",
                "Global_Status",
                "MAE_Change_pct",
                "Most_Drifted_Feature",
                "Low_Volume",
                "Recommendation"
            ]
        ],
        "alerts.csv"
    )

    left, right = st.columns(2)

    with left:

        fig = px.line(
            risk,
            x="Month",
            y="MAE_USD",
            markers=True,
            title="Monthly Model Performance"
        )

        fig.add_hline(
            y=reference["MAE"],
            line_dash="dash",
            annotation_text="Reference MAE"
        )

        chart(fig)

    with right:

        chart(
            px.bar(
                risk,
                x="Month",
                y="WAPE_pct",
                title="Weighted Absolute Percentage Error"
            )
        )

    st.warning(
        "April and July require priority investigation. "
        "Both periods also have relatively low transaction volumes."
    )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance")

    comparison = read("model_comparison.csv")
    monthly = read("monthly_performance.csv")
    evaluation = read("final_evaluation.csv")

    chart(
        px.bar(
            comparison.sort_values("MAE"),
            x="MAE",
            y="Model",
            color="Model",
            orientation="h",
            title="Model Comparison - Validation MAE"
        )
    )

    table(comparison, "model_comparison.csv")

    metric = st.selectbox(
        "Performance metric",
        ["MAE", "RMSE", "R2", "Mean_Bias", "Median_AE"]
    )

    fig = px.line(
        monthly,
        x="Month",
        y=metric,
        markers=True,
        title=f"Monthly {metric}"
    )

    reference = evaluation[
        evaluation["Dataset"] == "Validation"
    ].iloc[0]

    fig.add_hline(
        y=float(reference[metric]),
        line_dash="dash",
        annotation_text="March reference"
    )

    chart(fig)

    st.subheader("Manufacturer Performance")

    manufacturers = read("manufacturer_performance.csv").copy()

    manufacturers["WAPE_pct"] = (
        100 * manufacturers["MAE"]
        / manufacturers["Mean_Actual_Price"]
    )

    minimum = st.slider(
        "Minimum transactions",
        100, 1000, 100, step=100
    )

    manufacturers = manufacturers[
        manufacturers["Transactions"] >= minimum
    ]

    rank_metric = st.selectbox(
        "Ranking metric",
        ["MAE", "WAPE_pct"]
    )

    chart(
        px.bar(
            manufacturers.nlargest(15, rank_metric),
            x=rank_metric,
            y="Manufacturer",
            orientation="h",
            title="Top 15 Manufacturers by Error"
        )
    )

    table(manufacturers, "manufacturer_performance.csv")

    st.subheader("Vehicle Segments")

    table(
        read("vehicle_segment_performance.csv"),
        "vehicle_segment_performance.csv"
    )


# ==================================================
# DATA DRIFT
# ==================================================

elif page == "Data Drift":

    st.header("Data Drift Detection")

    drift = read("data_drift.csv")

    matrix = drift.pivot(
        index="Feature",
        columns="Month",
        values="PSI"
    )

    chart(
        px.imshow(
            matrix,
            color_continuous_scale="RdYlGn_r",
            zmin=0,
            zmax=0.25,
            aspect="auto",
            title="Population Stability Index Heatmap"
        )
    )

    st.caption(
        "PSI < 0.10: Stable | "
        "0.10 to <0.25: Warning | "
        "PSI >= 0.25: Critical. Exploratory thresholds."
    )

    month = st.selectbox(
        "Monitoring month",
        sorted(drift["Month"].unique())
    )

    selected = drift[drift["Month"] == month]

    chart(
        px.bar(
            selected.sort_values("PSI"),
            x="PSI",
            y="Feature",
            orientation="h",
            color="Drift_Status",
            color_discrete_map=COLORS,
            title=f"Feature Drift - {month}"
        )
    )

    table(selected, "data_drift.csv")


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



# ==================================================
# PREDICTION DRIFT
# ==================================================

elif page == "Prediction Drift":

    st.header("Prediction & Target Drift")

    drift = read("prediction_drift.csv")

    fig = px.line(
        drift,
        x="Month",
        y="PSI",
        color="Variable",
        markers=True,
        title="Prediction and Target Stability"
    )

    fig.add_hline(
        y=0.10,
        line_dash="dash",
        annotation_text="Warning"
    )

    fig.add_hline(
        y=0.25,
        line_dash="dash",
        annotation_text="Critical"
    )

    chart(fig)

    chart(
        px.bar(
            drift,
            x="Month",
            y="Mean_Change_pct",
            color="Variable",
            barmode="group",
            title="Mean Price Change vs Reference (%)"
        )
    )

    table(drift, "prediction_drift.csv")

    month = st.selectbox(
        "Monitoring month",
        sorted(drift["Month"].unique())
    )

    variable = st.radio(
        "Distribution",
        ["predicted_price", "actual_price"],
        horizontal=True
    )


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

    st.info(
        "Prediction drift can be monitored without observed prices. "
        "Target drift and performance monitoring require actual outcomes."
    )


# ==================================================
# BUSINESS RISK
# ==================================================

elif page == "Business Risk":

    st.header("Business Risk Analysis")

    risk = read("business_risk.csv")

    month = st.selectbox(
        "Monitoring month",
        risk["Month"].tolist()
    )

    row = risk[risk["Month"] == month].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "WAPE",
        f"{row['WAPE_pct']:.2f}%"
    )

    c2.metric(
        "Gross Overestimation",
        f"${row['Gross_Overestimation_USD']:,.0f}"
    )

    c3.metric(
        "Gross Underestimation",
        f"${row['Gross_Underestimation_USD']:,.0f}"
    )

    c4.metric(
        "Invalid Predictions",
        int(row["Non_Positive_Predictions"])
    )

    chart(
        px.bar(
            risk,
            x="Month",
            y=[
                "Gross_Overestimation_USD",
                "Gross_Underestimation_USD"
            ],
            barmode="group",
            title="Gross Prediction Gaps"
        )
    )

    chart(
        px.line(
            risk,
            x="Month",
            y="Mean_Bias_USD",
            markers=True,
            title="Mean Prediction Bias"
        )
    )

    chart(
        px.bar(
            risk,
            x="Month",
            y="Non_Positive_Rate_pct",
            title="Invalid Prediction Rate (%)"
        )
    )

    table(risk, "business_risk.csv")

    st.warning(
        "Prediction gaps are not actual financial losses. "
        "Raw non-positive predictions require business-rule validation."
    )


# ==================================================
# GEOGRAPHICAL ANALYSIS
# ==================================================

elif page == "Geographical Analysis":

    st.header("Geographical Impact Analysis")

    summary = read("state_impact_summary.csv")
    states = read("state_impact.csv")

    chart(
        px.bar(
            summary,
            x="Month",
            y=[
                "Composition_Effect_USD",
                "Within_Group_Effect_USD",
                "Support_Change_USD"
            ],
            barmode="relative",
            title="Decomposition of MAE Change"
        )
    )

    table(summary, "state_impact_summary.csv")

    month = st.selectbox(
        "Monitoring month",
        summary["Month"].tolist()
    )

    selected = states[states["Month"] == month].copy()

    metric = st.selectbox(
        "Map metric",
        [
            "Current_MAE",
            "Current_Count",
            "Total_Contribution_USD"
        ]
    )

    valid_states = set(
        "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA "
        "KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
        "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT "
        "VA WA WV WI WY DC".split()
    )

    selected["State_Code"] = (
        selected["state"].astype(str).str.upper()
    )

    map_data = selected[
        selected["State_Code"].isin(valid_states)
        & (selected["Current_Count"] > 0)
    ]

    minimum_count = st.slider(
        "Minimum current transactions per state",
        min_value=1,
        max_value=500,
        value=100,
        step=1
    )

    excluded_states = (
        map_data["Current_Count"] < minimum_count
    ).sum()

    map_data = map_data[
        map_data["Current_Count"] >= minimum_count
    ]

    st.caption(
        f"{excluded_states} mapped states excluded "
        "by the minimum-volume filter. "
        "Public geographical reports exclude small groups."
    )

    if map_data.empty:
        st.warning(
            "No states meet the current volume threshold."
        )

    if not map_data.empty:

        chart(
            px.choropleth(
                map_data,
                locations="State_Code",
                locationmode="USA-states",
                scope="usa",
                color=metric,
                hover_data=[
                    "Reference_Count",
                    "Current_Count",
                    "Low_Group_Volume"
                ],
                title=f"Geographical Monitoring - {month}"
            )
        )

    table(selected, "state_impact.csv")

    st.info(
        "The decomposition is an accounting identity, "
        "not proof of geographical causality."
    )


# ==================================================
# STRESS TESTING
# ==================================================

elif page == "Stress Testing":

    st.header("Controlled Drift Stress Testing")

    stress = read("stress_test_results.csv")

    injected = stress[
        stress["Scenario"] != "S0_Control"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Checks Passed",
        f"{(stress['Detection_Result'] == 'PASS').sum()}/{len(stress)}"
    )

    c2.metric(
        "Injected Drifts Detected",
        f"{(injected['Detection_Result'] == 'PASS').sum()}/{len(injected)}"
    )

    c3.metric(
        "Control Scenario",
        stress.loc[
            stress["Scenario"] == "S0_Control",
            "Detection_Result"
        ].iloc[0]
    )

    chart(
        px.bar(
            stress,
            x="Scenario",
            y="MAE_Change_pct",
            color="MAE_Change_pct",
            color_continuous_scale="YlOrRd",
            title="Impact of Synthetic Drift on Model Performance"
        )
    )

    chart(
        px.bar(
            stress,
            x="Scenario",
            y=[
                "Highest_Input_PSI",
                "Prediction_PSI",
                "Target_PSI"
            ],
            barmode="group",
            title="Drift Detection by Scenario"
        )
    )

    table(stress, "stress_test_results.csv")

    details = read("stress_test_drift_details.csv")

    scenario = st.selectbox(
        "Inspect scenario",
        stress["Scenario"].tolist()
    )

    table(
        details[details["Scenario"] == scenario],
        "stress_test_drift_details.csv"
    )

    st.warning(
        "These experiments are synthetic. "
        "The control scenario triggered a trim warning. "
        "Feature-specific threshold calibration remains necessary."
    )


# ==================================================
# MODEL INFORMATION
# ==================================================

elif page == "Model Information":

    st.header("Model Information & Methodology")

    evaluation = read("final_evaluation.csv")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Transactions", "357,181")
    c2.metric("Input Features", "15")
    c3.metric("CatBoost Trees", "600")

    st.subheader("Final Model Evaluation")

    table(evaluation, "final_evaluation.csv")

    importance = read("catboost_full_importance.csv")

    chart(
        px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="CatBoost Feature Importance"
        )
    )

    st.subheader("Project Architecture")

    st.code("""
    Raw Vehicle Transactions
              |
              v
    Data Cleaning & Feature Engineering
              |
              v
    Temporal Train / Validation / Test Split
              |
              v
    CatBoost Regression
              |
              v
    Model Performance & Drift Detection
              |
              v
    Business Risk & Geographical Analysis
              |
              v
    Controlled Stress Testing
              |
              v
    Interactive Monitoring Dashboard
    """, language="text")

    st.subheader("Methodology & Limitations")

    st.markdown("""
    - Public historical automobile auction dataset.
    - 558,837 original transactions.
    - 558,799 cleaned transactions.
    - Chronological validation and testing.
    - Fixed CatBoost model during monitoring.
    - Population Stability Index and Kolmogorov-Smirnov.
    - Exploratory alert thresholds.
    - Synthetic controlled drift simulations.
    - March validation also used for model selection.
    - Historical resale price prediction, not a contractual
      three-year residual value forecast.
    - Feature importance and drift do not establish causality.
    - Prediction gaps do not represent actual financial losses.
    """)


st.divider()

st.caption(
    "AutoValue Monitor | Sohaib Amal | "
    "Data Science & Model Monitoring | 2026"
)

