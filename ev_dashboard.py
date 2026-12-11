
# ============================================================
# EV CHARGING DEMAND - STREAMLIT DASHBOARD
# ============================================================

import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_PATH = r"F:\GUVI - Projects\EVCharging Demand"

DATA_PATH = os.path.join(
    BASE_PATH, "Data", "ChargingRecords - Cleaned.csv"
)

REGRESSION_MODEL_PATH = os.path.join(
    BASE_PATH, "Models", "regression",
    "regression_artifacts.pkl"
)

CLASSIFICATION_MODEL_PATH = os.path.join(
    BASE_PATH, "Models", "classification",
    "classification_artifacts.pkl"
)

REGRESSION_RESULTS_PATH = os.path.join(
    BASE_PATH, "Results", "regression",
    "regression_model_comparison.csv"
)

REGRESSION_IMPORTANCE_PATH = os.path.join(
    BASE_PATH, "Results", "regression",
    "regression_feature_importance.csv"
)

CLASSIFICATION_RESULTS_PATH = os.path.join(
    BASE_PATH, "Results", "classification",
    "classification_model_comparison.csv"
)

CLASSIFICATION_METRICS_PATH = os.path.join(
    BASE_PATH, "Results", "classification",
    "classification_test_metrics.csv"
)

CLASSIFICATION_IMPORTANCE_PATH = os.path.join(
    BASE_PATH, "Results", "classification",
    "classification_feature_importance.csv"
)

FORECAST_PATH = os.path.join(
    BASE_PATH, "Results", "time_series",
    "forecast_comparison.csv"
)

TIME_SERIES_RESULTS_PATH = os.path.join(
    BASE_PATH, "Results", "time_series",
    "forecasting_results.csv"
)

TIME_SERIES_METRICS_PATH = os.path.join(
    BASE_PATH, "Results", "time_series",
    "best_model_metrics.csv"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EV Charging Demand Analytics",
    page_icon="⚡",
    layout="wide"
)


# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data(path):

    data = pd.read_csv(path)

    if "StartDatetime" in data.columns:
        data["StartDatetime"] = pd.to_datetime(
            data["StartDatetime"],
            errors="coerce"
        )

    if "EndDatetime" in data.columns:
        data["EndDatetime"] = pd.to_datetime(
            data["EndDatetime"],
            errors="coerce"
        )

    return data


@st.cache_data
def load_csv(path):

    if os.path.exists(path):
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_resource
def load_joblib(path):

    if os.path.exists(path):
        return joblib.load(path)

    return None


# Check dataset availability

if not os.path.exists(DATA_PATH):

    st.error(
        f"Dataset not found at: {DATA_PATH}"
    )

    st.stop()


df = load_data(DATA_PATH)


# Load model artifacts

regression_artifacts = load_joblib(
    REGRESSION_MODEL_PATH
)

classification_artifacts = load_joblib(
    CLASSIFICATION_MODEL_PATH
)


# Load saved results

regression_results = load_csv(
    REGRESSION_RESULTS_PATH
)

regression_importance = load_csv(
    REGRESSION_IMPORTANCE_PATH
)

classification_results = load_csv(
    CLASSIFICATION_RESULTS_PATH
)

classification_metrics = load_csv(
    CLASSIFICATION_METRICS_PATH
)

classification_importance = load_csv(
    CLASSIFICATION_IMPORTANCE_PATH
)

forecast_df = load_csv(
    FORECAST_PATH
)

time_series_results = load_csv(
    TIME_SERIES_RESULTS_PATH
)

time_series_metrics = load_csv(
    TIME_SERIES_METRICS_PATH
)


# ============================================================
# 4. DASHBOARD TITLE
# ============================================================

st.title("⚡ EV Charging Demand Analytics")

st.markdown(
    """
    Interactive dashboard for analyzing EV charging demand,
    evaluating machine learning models and understanding
    historical demand forecasts.
    """
)

st.divider()


# ============================================================
# 5. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Overview",
        "Exploratory Data Analysis",
        "Regression Analysis",
        "Classification Analysis",
        "Time Series Forecasting",
        "Model Information"
    ]
)


# Apply filters

filtered_df = df.copy()

if "Location" in df.columns:

    locations = sorted(
        df["Location"].dropna().astype(str).unique()
    )

    selected_locations = st.sidebar.multiselect(
        "Select Location",
        locations,
        default=locations
    )

    filtered_df = filtered_df[
        filtered_df["Location"].astype(str).isin(
            selected_locations
        )
    ]


if "ChargerType" in filtered_df.columns:

    charger_types = sorted(
        filtered_df["ChargerType"].dropna().astype(str).unique()
    )

    selected_chargers = st.sidebar.multiselect(
        "Select Charger Type",
        charger_types,
        default=charger_types
    )

    filtered_df = filtered_df[
        filtered_df["ChargerType"].astype(str).isin(
            selected_chargers
        )
    ]


if "ChargerCompany" in filtered_df.columns:

    companies = sorted(
        filtered_df["ChargerCompany"].dropna().astype(str).unique()
    )

    selected_companies = st.sidebar.multiselect(
        "Select Charger Company",
        companies,
        default=companies
    )

    filtered_df = filtered_df[
        filtered_df["ChargerCompany"].astype(str).isin(
            selected_companies
        )
    ]


if "StartDatetime" in filtered_df.columns:

    valid_dates = filtered_df["StartDatetime"].dropna()

    if not valid_dates.empty:

        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        selected_dates = st.sidebar.date_input(
            "Select Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:

            start_date, end_date = selected_dates

            filtered_df = filtered_df[
                filtered_df["StartDatetime"].dt.date.between(
                    start_date, end_date
                )
            ]


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.header("EV Charging Overview")

    total_sessions = len(filtered_df)

    total_demand = (
        filtered_df["Demand"].sum()
        if "Demand" in filtered_df.columns
        else 0
    )

    average_demand = (
        filtered_df["Demand"].mean()
        if total_sessions > 0 and "Demand" in filtered_df.columns
        else 0
    )

    unique_locations = (
        filtered_df["Location"].nunique()
        if "Location" in filtered_df.columns
        else 0
    )

    unique_chargers = (
        filtered_df["ChargerID"].nunique()
        if "ChargerID" in filtered_df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Charging Sessions",
        f"{total_sessions:,}"
    )

    col2.metric(
        "Total Demand",
        f"{total_demand:,.2f}"
    )

    col3.metric(
        "Average Demand",
        f"{average_demand:,.2f}"
    )

    col4.metric(
        "Unique Locations",
        f"{unique_locations:,}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Demand by Location")

        if {"Location", "Demand"}.issubset(filtered_df.columns):

            location_demand = (
                filtered_df.groupby("Location")["Demand"]
                .sum()
                .reset_index()
                .sort_values("Demand", ascending=False)
            )

            fig = px.bar(
                location_demand,
                x="Location",
                y="Demand",
                title="Total Demand by Location"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        st.subheader("Demand by Charger Type")

        if {"ChargerType", "Demand"}.issubset(filtered_df.columns):

            charger_demand = (
                filtered_df.groupby("ChargerType")["Demand"]
                .sum()
                .reset_index()
            )

            fig = px.pie(
                charger_demand,
                names="ChargerType",
                values="Demand",
                title="Demand Distribution by Charger Type"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Charging Demand Over Time")

    if {"StartDatetime", "Demand"}.issubset(filtered_df.columns):

        trend_df = (
            filtered_df.dropna(subset=["StartDatetime"])
            .set_index("StartDatetime")
            .resample("D")["Demand"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            trend_df,
            x="StartDatetime",
            y="Demand",
            title="Daily Charging Demand"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True
    )


# ============================================================
# 7. EXPLORATORY DATA ANALYSIS PAGE
# ============================================================

elif page == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        f"{filtered_df.shape[0]:,}"
    )

    col2.metric(
        "Columns",
        f"{filtered_df.shape[1]:,}"
    )

    col3.metric(
        "Missing Values",
        f"{filtered_df.isnull().sum().sum():,}"
    )

    st.divider()

    st.subheader("Demand Distribution")

    if "Demand" in filtered_df.columns:

        fig = px.histogram(
            filtered_df,
            x="Demand",
            nbins=30,
            title="Distribution of Charging Demand"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    col1, col2 = st.columns(2)

    with col1:

        if {"ChargerType", "Demand"}.issubset(filtered_df.columns):

            fig = px.box(
                filtered_df,
                x="ChargerType",
                y="Demand",
                title="Demand by Charger Type"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        if {"Location", "Demand"}.issubset(filtered_df.columns):

            fig = px.box(
                filtered_df,
                x="Location",
                y="Demand",
                title="Demand by Location"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Correlation Analysis")

    numeric_df = filtered_df.select_dtypes(
        include=np.number
    )

    if not numeric_df.empty:

        correlation = numeric_df.corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            aspect="auto",
            title="Numerical Feature Correlation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Descriptive Statistics")

    st.dataframe(
        filtered_df.describe(include="all").T,
        use_container_width=True
    )


# ============================================================
# 8. REGRESSION ANALYSIS PAGE
# ============================================================

elif page == "Regression Analysis":

    st.header("Regression Model Analysis")

    if not regression_results.empty:

        st.subheader("Regression Model Comparison")

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "RMSE" in regression_results.columns:

            fig = px.bar(
                regression_results.sort_values("RMSE"),
                x="Model",
                y="RMSE",
                title="Regression Models - RMSE Comparison",
                text_auto=".3f"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        if "R2 Score" in regression_results.columns:

            fig = px.bar(
                regression_results.sort_values(
                    "R2 Score",
                    ascending=False
                ),
                x="Model",
                y="R2 Score",
                title="Regression Models - R² Comparison",
                text_auto=".3f"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning("Regression model comparison file not found.")

    st.divider()

    if regression_artifacts is not None:

        st.subheader("Best Regression Model")

        st.success(
            f"Best Model: {regression_artifacts['best_model_name']}"
        )

        st.write(
            "Uses StandardScaler:",
            regression_artifacts["uses_scaling"]
        )

    if not regression_importance.empty:

        st.subheader("Regression Feature Importance")

        if {"Feature", "Importance"}.issubset(regression_importance.columns):

            importance = regression_importance.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Important Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                regression_importance,
                use_container_width=True
            )


# ============================================================
# 9. CLASSIFICATION ANALYSIS PAGE
# ============================================================

elif page == "Classification Analysis":

    st.header("Classification Model Analysis")

    if not classification_metrics.empty:

        st.subheader("Best Classification Model")

        metrics = classification_metrics.iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.3f}"
        )

        col2.metric(
            "Precision",
            f"{metrics['Precision']:.3f}"
        )

        col3.metric(
            "Recall",
            f"{metrics['Recall']:.3f}"
        )

        col4.metric(
            "F1 Score",
            f"{metrics['F1 Score']:.3f}"
        )

        st.write(
            "Best Model:",
            metrics["Best Model"]
        )

        st.write(
            "Demand Threshold:",
            metrics["Demand Threshold"]
        )

        st.write(
            "Sampling Technique:",
            metrics["Sampling Technique"]
        )

    else:

        st.warning("Classification test metrics file not found.")

    st.divider()

    if not classification_results.empty:

        st.subheader("Classification Model Comparison")

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        if "F1 Score" in classification_results.columns:

            fig = px.bar(
                classification_results,
                x="Model",
                y="F1 Score",
                title="Classification Models - F1 Score"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    if classification_artifacts is not None:

        st.subheader("Saved Classification Model")

        st.success(
            f"Best Model: {classification_artifacts['model_name']}"
        )

        st.write(
            "Uses StandardScaler:",
            classification_artifacts["uses_scaling"]
        )

    if not classification_importance.empty:

        st.subheader("Classification Feature Importance")

        if {"Feature", "Importance"}.issubset(classification_importance.columns):

            importance = classification_importance.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Classification Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ============================================================
# 10. TIME SERIES FORECASTING PAGE
# ============================================================

elif page == "Time Series Forecasting":

    st.header("Time Series Forecasting Analysis")

    if not time_series_metrics.empty:

        best_ts = time_series_metrics.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Forecasting Model",
            str(best_ts["Best Model"])
        )

        col2.metric(
            "MAE",
            f"{best_ts['MAE']:.3f}"
        )

        col3.metric(
            "RMSE",
            f"{best_ts['RMSE']:.3f}"
        )

    st.divider()

    if not time_series_results.empty:

        st.subheader("Forecasting Model Comparison")

        st.dataframe(
            time_series_results,
            use_container_width=True
        )

        if {"Model", "RMSE"}.issubset(time_series_results.columns):

            fig = px.bar(
                time_series_results.sort_values("RMSE"),
                x="Model",
                y="RMSE",
                title="Forecasting Models - RMSE Comparison"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.divider()

    if not forecast_df.empty:

        st.subheader("Actual vs Forecast Demand")

        forecast_columns = [
            col for col in forecast_df.columns
            if col != "Actual_Demand"
            and col != "Unnamed: 0"
        ]

        available_models = [
            col for col in forecast_columns
            if col in forecast_df.columns
        ]

        selected_forecasts = st.multiselect(
            "Select Forecasting Models",
            available_models,
            default=available_models
        )

        fig = go.Figure()

        x_values = (
            forecast_df["Unnamed: 0"]
            if "Unnamed: 0" in forecast_df.columns
            else forecast_df.index
        )

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=forecast_df["Actual_Demand"],
                mode="lines",
                name="Actual Demand"
            )
        )

        for model in selected_forecasts:

            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=forecast_df[model],
                    mode="lines",
                    name=model
                )
            )

        fig.update_layout(
            title="Actual Demand vs Forecasted Demand",
            xaxis_title="Test Observation",
            yaxis_title="Demand",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Forecast Data")

        st.dataframe(
            forecast_df,
            use_container_width=True
        )

        st.download_button(
            label="Download Forecast Results",
            data=forecast_df.to_csv(index=False),
            file_name="EV_Charging_Forecast_Results.csv",
            mime="text/csv",
            key="download_forecast"
        )

    else:

        st.warning("Forecast comparison file not found.")


# ============================================================
# 11. MODEL INFORMATION PAGE
# ============================================================

elif page == "Model Information":

    st.header("Machine Learning Model Information")

    st.subheader("Regression")

    if regression_artifacts is not None:

        st.write(
            "Model:",
            regression_artifacts["best_model_name"]
        )

        st.write(
            "Scaling:",
            regression_artifacts["uses_scaling"]
        )

        st.write(
            "Features:",
            regression_artifacts["features"]
        )

    else:

        st.warning("Regression model artifact not found.")

    st.divider()

    st.subheader("Classification")

    if classification_artifacts is not None:

        st.write(
            "Model:",
            classification_artifacts["model_name"]
        )

        st.write(
            "Sampling:",
            classification_artifacts["sampling_technique"]
        )

        st.write(
            "Demand Threshold:",
            classification_artifacts["demand_threshold"]
        )

        st.write(
            "Scaling:",
            classification_artifacts["uses_scaling"]
        )

        st.write(
            "Features:",
            classification_artifacts["features"]
        )

    else:

        st.warning("Classification model artifact not found.")

    st.divider()

    st.subheader("Time Series")

    if not time_series_metrics.empty:

        st.write(
            "Best Forecasting Model:",
            time_series_metrics.iloc[0]["Best Model"]
        )

    else:

        st.warning("Time-series model metrics not found.")

    st.divider()

    st.subheader("Project Dataset")

    st.write("Dataset shape:", df.shape)

    st.write("Dataset columns:", df.columns.tolist())


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "EV Charging Demand Analytics | Machine Learning & Time Series Forecasting"
)
