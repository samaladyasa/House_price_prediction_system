import pandas as pd
import streamlit as st

from src.config import FEATURE_DESCRIPTIONS, VISUALIZATIONS_DIR
from src.prediction import (
    generate_prediction_explanation,
    predict_house_price,
)
from src.ui_components import (
    get_cached_cleaning_report,
    get_cached_dataset,
    get_cached_eda_summary,
    get_cached_metrics,
    get_cached_model,
    get_zipcode_reference_table,
    inject_styles,
    render_hero,
    render_kpi_card,
    render_section_heading,
    render_styled_table,
)

st.set_page_config(
    page_title="House Price Prediction System | Codomax Solutions",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## Property Valuation")
        st.markdown("**Codomax Solutions** · Week 4")
        st.markdown("---")
        selected_page = st.radio(
            "Navigation",
            options=[
                "Home / Overview",
                "House Price Prediction",
                "Data Analysis",
                "Model Performance",
                "About Project",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Algorithm:** Linear Regression")
        st.markdown("**Dataset:** King County, WA")
        st.markdown("**Developer:** Adyasa Anusaya Samal")
    return selected_page


def render_home_page(
    dataset: pd.DataFrame,
    metrics: dict,
    cleaning_report: dict,
    eda_summary: dict,
) -> None:
    render_hero(
        "Codomax Solutions · AI/ML Internship · Week 4",
        "House Price Prediction System",
        "An end-to-end residential real estate valuation platform powered by "
        "Scikit-learn Linear Regression on verified King County housing sales data.",
    )

    test_metrics = metrics["test_metrics"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Cleaned Records",
            f"{cleaning_report['cleaned_rows']:,}",
            f"From {cleaning_report['raw_rows']:,} raw sales",
        )
    with col2:
        render_kpi_card(
            "Median Sale Price",
            f"${eda_summary['target_stats']['median']:,.0f}",
            f"Mean: ${eda_summary['target_stats']['mean']:,.0f}",
        )
    with col3:
        render_kpi_card(
            "Model R² Score",
            f"{test_metrics['r2_score']:.4f}",
            f"Test set ({metrics['test_samples']:,} homes)",
        )
    with col4:
        render_kpi_card(
            "Mean Absolute Error",
            f"${test_metrics['mae']:,.0f}",
            f"RMSE: ${test_metrics['rmse']:,.0f}",
        )

    st.write("")
    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Project Objective</h3>
                <p>
                    This Week 4 internship project delivers a complete machine learning
                    workflow that transforms raw residential sales records into accurate,
                    interpretable property price estimates through an interactive web interface.
                </p>
                <ul>
                    <li>Clean and validate real residential housing records with zero data leakage.</li>
                    <li>Identify key structural, quality, and location drivers of home prices.</li>
                    <li>Train, evaluate, and persist a Scikit-learn Linear Regression pipeline.</li>
                    <li>Serve real-time valuations from the saved model without retraining.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right_col:
        st.markdown(
            """
            <div class="info-panel">
                <h3>How the Prediction System Works</h3>
                <ul>
                    <li><strong>1. Data Ingestion:</strong> Loads cleaned King County property records across 70 ZIP codes.</li>
                    <li><strong>2. Feature Engineering:</strong> Derives property age, renovation indicator, and basement flag.</li>
                    <li><strong>3. Preprocessing Pipeline:</strong> Applies median imputation, StandardScaler, and OneHotEncoder.</li>
                    <li><strong>4. Regression Model:</strong> Predicts USD sale price via trained Linear Regression weights.</li>
                    <li><strong>5. Interactive Inference:</strong> Validates user inputs and explains the valuation estimate.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_heading("Key Capabilities & Dataset Snapshot")
    cap1, cap2, cap3 = st.columns(3)
    with cap1:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Robust ML Pipeline</h3>
                <p>Unified Scikit-learn <code>ColumnTransformer</code> and <code>Pipeline</code> serialized with Joblib for reproducible inference.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cap2:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Rich Visual Analytics</h3>
                <p>Correlation matrices, price distributions, bedroom pricing profiles, outlier box plots, and residual diagnostics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cap3:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Validated Predictions</h3>
                <p>Strict input validation, ZIP-code coordinate defaults, price-per-square-foot breakdown, and contextual explanations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Preview Cleaned Dataset Sample (First 10 Records)"):
        render_styled_table(dataset.head(10), include_index=False)


def render_prediction_page(dataset: pd.DataFrame, model, eda_summary: dict) -> None:
    render_hero(
        "Interactive Valuation Engine",
        "House Price Prediction",
        "Enter residential property characteristics below to generate an instant "
        "price estimate using the trained Linear Regression pipeline.",
    )

    zipcode_table = get_zipcode_reference_table()
    zipcode_options = zipcode_table["zipcode"].tolist()
    default_zip_index = zipcode_options.index("98103") if "98103" in zipcode_options else 0

    selected_zip = st.selectbox(
        "King County ZIP Code",
        options=zipcode_options,
        index=default_zip_index,
        help="Select the property's ZIP code to automatically populate neighborhood defaults.",
    )
    zip_row = zipcode_table.loc[zipcode_table["zipcode"] == selected_zip].iloc[0]

    with st.form("prediction_form"):
        render_section_heading("Structural Attributes")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
        with c2:
            bathrooms = st.number_input(
                "Bathrooms", min_value=0.5, max_value=10.0, value=2.0, step=0.25
            )
        with c3:
            floors = st.selectbox(
                "Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=2
            )
        with c4:
            property_age = st.number_input(
                "Property Age (Years)", min_value=0, max_value=130, value=30, step=1
            )

        render_section_heading("Area Specifications (sq ft)")
        a1, a2, a3 = st.columns(3)
        with a1:
            sqft_living = st.number_input(
                "Living Area (sq ft)", min_value=250, max_value=15000, value=2000, step=50
            )
        with a2:
            sqft_basement = st.number_input(
                "Basement Area (sq ft)", min_value=0, max_value=5000, value=400, step=50
            )
        with a3:
            sqft_lot = st.number_input(
                "Lot Size (sq ft)", min_value=400, max_value=1700000, value=6000, step=100
            )

        render_section_heading("Quality & Amenities")
        q1, q2, q3, q4, q5 = st.columns(5)
        with q1:
            grade = st.slider("Construction Grade", min_value=1, max_value=13, value=7)
        with q2:
            condition = st.slider("Condition Rating", min_value=1, max_value=5, value=3)
        with q3:
            view = st.slider("View Rating", min_value=0, max_value=4, value=0)
        with q4:
            waterfront_label = st.selectbox("Waterfront", options=["No", "Yes"], index=0)
        with q5:
            renovated_label = st.selectbox("Renovated", options=["No", "Yes"], index=0)

        with st.expander("Neighborhood & Coordinate Details (Auto-filled by ZIP Code)"):
            n1, n2, n3, n4 = st.columns(4)
            with n1:
                sqft_living15 = st.number_input(
                    "Avg. Neighbor Living Area",
                    min_value=300,
                    max_value=8000,
                    value=int(round(zip_row["sqft_living15"])),
                    step=25,
                )
            with n2:
                sqft_lot15 = st.number_input(
                    "Avg. Neighbor Lot Size",
                    min_value=400,
                    max_value=900000,
                    value=int(round(zip_row["sqft_lot15"])),
                    step=100,
                )
            with n3:
                lat = st.number_input(
                    "Latitude",
                    min_value=47.10,
                    max_value=47.80,
                    value=float(round(zip_row["lat"], 4)),
                    step=0.001,
                    format="%.4f",
                )
            with n4:
                lon = st.number_input(
                    "Longitude",
                    min_value=-122.60,
                    max_value=-121.30,
                    value=float(round(zip_row["long"], 4)),
                    step=0.001,
                    format="%.4f",
                )

        submit_button = st.form_submit_button(
            "Predict Property Price",
            type="primary",
            width="stretch",
        )

    if submit_button:
        user_inputs = {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": 1 if waterfront_label == "Yes" else 0,
            "view": view,
            "condition": condition,
            "grade": grade,
            "sqft_basement": sqft_basement,
            "property_age": property_age,
            "is_renovated": 1 if renovated_label == "Yes" else 0,
            "has_basement": 1 if sqft_basement > 0 else 0,
            "sqft_living15": sqft_living15,
            "sqft_lot15": sqft_lot15,
            "lat": lat,
            "long": lon,
            "zipcode": selected_zip,
        }
        try:
            result = predict_house_price(user_inputs, model=model)
            median_price = float(eda_summary["target_stats"]["median"])
            explanation = generate_prediction_explanation(
                user_inputs, result["predicted_price"], median_price
            )

            st.markdown(
                f"""
                <div class="prediction-banner">
                    <div class="prediction-label">Estimated Residential Property Value</div>
                    <div class="prediction-amount">${result['predicted_price']:,.2f}</div>
                    <div class="prediction-meta">
                        Estimated Price per sq ft: <strong>${result['price_per_sqft']:,.2f}</strong>
                        &nbsp;·&nbsp; ZIP Code: <strong>{selected_zip}</strong>
                        &nbsp;·&nbsp; Living Area: <strong>{sqft_living:,} sq ft</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="info-panel">
                    <h3>Valuation Explanation</h3>
                    <p>{explanation}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            with m1:
                zip_median = dataset.loc[dataset["zipcode"] == selected_zip, "price"].median()
                render_kpi_card(
                    f"ZIP {selected_zip} Median",
                    f"${zip_median:,.0f}",
                    "Historical local benchmark",
                )
            with m2:
                render_kpi_card(
                    "County Median Price",
                    f"${median_price:,.0f}",
                    "Cleaned dataset benchmark",
                )
            with m3:
                delta_pct = ((result["predicted_price"] - zip_median) / zip_median) * 100.0
                render_kpi_card(
                    "vs. Local ZIP Median",
                    f"{delta_pct:+.1f}%",
                    "Relative price positioning",
                )
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


def render_analysis_page(
    dataset: pd.DataFrame,
    cleaning_report: dict,
    eda_summary: dict,
) -> None:
    render_hero(
        "Exploratory Data Analysis",
        "Data Analysis & Insights",
        "Statistical summaries, data-cleaning diagnostics, feature correlations, "
        "and visual distributions across the King County housing dataset.",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Raw Rows", f"{cleaning_report['raw_rows']:,}", "Initial CSV records")
    with k2:
        render_kpi_card("Cleaned Rows", f"{cleaning_report['cleaned_rows']:,}", "After validation & outlier trim")
    with k3:
        render_kpi_card("Unique ZIP Codes", f"{eda_summary['unique_zipcodes']}", "Geographic coverage")
    with k4:
        render_kpi_card(
            "Missing Values",
            f"{cleaning_report['total_missing_values_after']}",
            f"Before cleaning: {cleaning_report['total_missing_values_before']}",
        )

    render_section_heading("Data Quality & Feature Overview")
    tab1, tab2, tab3 = st.tabs(
        ["Descriptive Statistics", "Correlation Table", "Feature Dictionary"]
    )
    with tab1:
        render_styled_table(dataset.describe().T.round(2), include_index=True)
    with tab2:
        corr_df = pd.DataFrame(
            [
                {"Feature": feat, "Pearson Correlation with Price": val}
                for feat, val in eda_summary["top_correlations"].items()
            ]
        )
        render_styled_table(corr_df, include_index=False)
    with tab3:
        dict_df = pd.DataFrame(
            [
                {"Feature": feat, "Description": desc}
                for feat, desc in FEATURE_DESCRIPTIONS.items()
            ]
        )
        render_styled_table(dict_df, include_index=False)

    render_section_heading("Key Visualizations")
    row1_a, row1_b = st.columns(2)
    with row1_a:
        st.image(
            str(VISUALIZATIONS_DIR / "price_distribution.png"),
            caption="House price distribution with mean and median reference lines.",
            width="stretch",
        )
    with row1_b:
        st.image(
            str(VISUALIZATIONS_DIR / "sqft_living_vs_price.png"),
            caption="Relationship between living area (sq ft) and property sale price.",
            width="stretch",
        )

    row2_a, row2_b = st.columns(2)
    with row2_a:
        st.image(
            str(VISUALIZATIONS_DIR / "bedrooms_vs_avg_price.png"),
            caption="Average residential property price grouped by bedroom count.",
            width="stretch",
        )
    with row2_b:
        st.image(
            str(VISUALIZATIONS_DIR / "price_by_grade.png"),
            caption="Price distribution segmented by King County construction grade.",
            width="stretch",
        )

    st.image(
        str(VISUALIZATIONS_DIR / "correlation_heatmap.png"),
        caption="Lower-triangle Pearson correlation heatmap for numeric property features.",
        width="stretch",
    )
    st.image(
        str(VISUALIZATIONS_DIR / "feature_boxplots.png"),
        caption="Box plots illustrating spread and outlier behavior of key numeric variables.",
        width="stretch",
    )


def render_model_performance_page(metrics: dict) -> None:
    render_hero(
        "Regression Diagnostics",
        "Model Performance",
        "Evaluation metrics, coefficient interpretation, actual-versus-predicted "
        "accuracy, and residual error diagnostics from the trained Linear Regression pipeline.",
    )

    test_metrics = metrics["test_metrics"]
    train_metrics = metrics["train_metrics"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("R² Score (Test)", f"{test_metrics['r2_score']:.4f}", f"Train: {train_metrics['r2_score']:.4f}")
    with m2:
        render_kpi_card("MAE (Test)", f"${test_metrics['mae']:,.2f}", "Mean absolute error")
    with m3:
        render_kpi_card("RMSE (Test)", f"${test_metrics['rmse']:,.2f}", "Root mean squared error")
    with m4:
        render_kpi_card("MSE (Test)", f"{test_metrics['mse']:,.0f}", "Mean squared error (USD²)")

    render_section_heading("Training & Evaluation Configuration")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="info-panel">
                <h3>Pipeline Details</h3>
                <ul>
                    <li><strong>Algorithm:</strong> {metrics['algorithm']}</li>
                    <li><strong>Target Variable:</strong> <code>{metrics['target_column']}</code></li>
                    <li><strong>Train / Test Split:</strong> 80% / 20% (random_state={metrics['random_state']})</li>
                    <li><strong>Training Samples:</strong> {metrics['train_samples']:,}</li>
                    <li><strong>Testing Samples:</strong> {metrics['test_samples']:,}</li>
                    <li><strong>Input Features:</strong> {metrics['num_input_features']} raw → {metrics['num_transformed_features']} transformed</li>
                    <li><strong>Model Intercept:</strong> ${metrics['intercept']:,.2f}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        metrics_compare = pd.DataFrame(
            [
                {
                    "Metric": "MAE (USD)",
                    "Training Set": f"${train_metrics['mae']:,.2f}",
                    "Testing Set": f"${test_metrics['mae']:,.2f}",
                },
                {
                    "Metric": "MSE (USD²)",
                    "Training Set": f"{train_metrics['mse']:,.2f}",
                    "Testing Set": f"{test_metrics['mse']:,.2f}",
                },
                {
                    "Metric": "RMSE (USD)",
                    "Training Set": f"${train_metrics['rmse']:,.2f}",
                    "Testing Set": f"${test_metrics['rmse']:,.2f}",
                },
                {
                    "Metric": "R² Score",
                    "Training Set": f"{train_metrics['r2_score']:.4f}",
                    "Testing Set": f"{test_metrics['r2_score']:.4f}",
                },
                {
                    "Metric": "MAPE (%)",
                    "Training Set": f"{train_metrics['mape_percent']:.2f}%",
                    "Testing Set": f"{test_metrics['mape_percent']:.2f}%",
                },
            ]
        )
        render_styled_table(metrics_compare, include_index=False)

    render_section_heading("Diagnostic Plots")
    p1, p2 = st.columns(2)
    with p1:
        st.image(
            str(VISUALIZATIONS_DIR / "actual_vs_predicted.png"),
            caption="Actual versus predicted house prices on the held-out test set.",
            width="stretch",
        )
    with p2:
        st.image(
            str(VISUALIZATIONS_DIR / "residual_analysis.png"),
            caption="Residual error distribution and scatter against predicted prices.",
            width="stretch",
        )

    st.image(
        str(VISUALIZATIONS_DIR / "feature_coefficients.png"),
        caption="Top standardized Linear Regression coefficients for numeric features.",
        width="stretch",
    )

    render_section_heading("Sample Actual vs. Predicted Records")
    sample_df = pd.DataFrame(metrics["sample_predictions"])
    formatted_sample = pd.DataFrame(
        {
            "Actual Price (USD)": sample_df["actual_price"].map(lambda v: f"${v:,.2f}"),
            "Predicted Price (USD)": sample_df["predicted_price"].map(lambda v: f"${v:,.2f}"),
            "Error (USD)": sample_df["error"].map(lambda v: f"${v:+,.2f}"),
        }
    )
    render_styled_table(formatted_sample, include_index=False)


def render_about_page() -> None:
    render_hero(
        "Internship Deliverable Overview",
        "About Project",
        "Documentation of project metadata, organization details, technical stack, "
        "and engineering scope for Week 4.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Project Information</h3>
                <ul>
                    <li><strong>Project Title:</strong> House Price Prediction System</li>
                    <li><strong>Developer:</strong> Adyasa Anusaya Samal</li>
                    <li><strong>Organization:</strong> Codomax Solutions</li>
                    <li><strong>Program:</strong> AI/ML Internship</li>
                    <li><strong>Project Designation:</strong> Week 4</li>
                    <li><strong>Primary Algorithm:</strong> Linear Regression</li>
                    <li><strong>Frontend Framework:</strong> Streamlit</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Technology Stack</h3>
                <div class="badge-row">
                    <span class="tech-badge">Python 3.11</span>
                    <span class="tech-badge">Pandas</span>
                    <span class="tech-badge">NumPy</span>
                    <span class="tech-badge">Scikit-learn</span>
                    <span class="tech-badge">Matplotlib</span>
                    <span class="tech-badge">Seaborn</span>
                    <span class="tech-badge">Joblib</span>
                    <span class="tech-badge">Streamlit</span>
                    <span class="tech-badge">Pytest</span>
                    <span class="tech-badge">Git & GitHub</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="info-panel">
            <h3>Project Objective & Scope</h3>
            <p>
                The House Price Prediction System demonstrates the complete supervised
                machine learning lifecycle on real residential property sales data from
                King County, Washington. It covers data ingestion, validation, cleaning,
                feature engineering, exploratory data analysis, leakage-free preprocessing,
                Linear Regression modeling, diagnostic evaluation, Joblib persistence,
                automated testing, and deployment-ready web serving with Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    page = render_sidebar()
    try:
        model = get_cached_model()
        dataset = get_cached_dataset()
        metrics = get_cached_metrics()
        cleaning_report = get_cached_cleaning_report()
        eda_summary = get_cached_eda_summary()
    except FileNotFoundError as exc:
        st.error(
            f"Required project artifact is missing: {exc}\n\n"
            "Run the preprocessing, EDA, and model training modules first."
        )
        st.stop()

    if page == "Home / Overview":
        render_home_page(dataset, metrics, cleaning_report, eda_summary)
    elif page == "House Price Prediction":
        render_prediction_page(dataset, model, eda_summary)
    elif page == "Data Analysis":
        render_analysis_page(dataset, cleaning_report, eda_summary)
    elif page == "Model Performance":
        render_model_performance_page(metrics)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
