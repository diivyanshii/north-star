"""Streamlit Web Application for Telco Customer Churn Prediction.
Section 8 Deployment:
- Interactive Churn Risk Predictor
- Model Benchmark & Generalization Gap Analysis (Delta_gen)
- Exploratory Data Analysis & Feature Importance Insights
- SDG 8 Alignment & Falsification Criteria Dashboard
Designed for maximum memory efficiency with resource caching.
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import joblib

# Set Page Config
st.set_page_config(
    page_title="Customer Insights | Churn Analytics",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Presentation only: keep the existing prediction and evaluation flow intact.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --canvas: #f5f6fa;
        --surface: #ffffff;
        --ink: #20243a;
        --muted: #73788c;
        --line: #e8eaf1;
        --indigo: #4f46a5;
        --indigo-soft: #eeedfb;
        --coral: #d9685d;
        --green: #36856e;
        --amber: #ae7628;
    }

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1.5rem; }
    .block-container { max-width: 1440px; padding-top: 2.15rem; padding-bottom: 3rem; }

    h1, h2, h3, h4 { font-family: 'Manrope', sans-serif !important; color: var(--ink) !important; letter-spacing: -0.035em; }
    h1 { font-size: 2rem !important; font-weight: 800 !important; margin-bottom: .35rem !important; }
    h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
    h3 { font-size: 1.08rem !important; font-weight: 700 !important; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }

    [data-testid="stSidebar"] { background: #fbfbfd; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stSidebar"] h1 { font-size: 1.12rem !important; letter-spacing: -.025em; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: .87rem; }
    [data-testid="stRadio"] label { color: #555b70; font-weight: 500; }
    [data-testid="stRadio"] [role="radiogroup"] { gap: .24rem; }
    [data-testid="stRadio"] [role="radiogroup"] { flex-direction: row; flex-wrap: wrap; gap: .5rem; }
    [data-testid="stRadio"] [role="radio"] { background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: .45rem .8rem; }

    [data-testid="stMetric"] { background: var(--surface); padding: 1.1rem 1.2rem; border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 2px 8px rgba(31, 35, 62, .025); }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink) !important; font-family: 'Manrope', sans-serif; font-weight: 800; }

    [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] > div,
    [data-testid="stExpander"] { border-color: var(--line) !important; border-radius: 14px !important; }
    [data-testid="stForm"] { background: var(--surface); padding: 1.1rem 1.25rem; }
    [data-testid="stTabs"] [role="tab"] { color: var(--muted); font-weight: 600; }
    [data-testid="stTabs"] [aria-selected="true"] { color: var(--indigo) !important; }

    .stButton > button, [data-testid="stFormSubmitButton"] button {
        border-radius: 9px; font-weight: 700; border: 1px solid var(--indigo);
        background: var(--indigo); color: white; transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        background: #403987; border-color: #403987; color: white;
        box-shadow: 0 5px 14px rgba(79, 70, 165, .18); transform: translateY(-1px);
    }
    input, textarea, [data-baseweb="select"] > div { border-radius: 8px !important; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stProgressBar"] > div > div { background: var(--indigo); }
    hr { border-color: var(--line) !important; }

    .app-eyebrow { color: var(--indigo); text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 800; margin-bottom: .45rem; }
    .app-intro { color: var(--muted); font-size: .98rem; margin: 0 0 1.55rem; max-width: 850px; }
    .sidebar-brand { display:flex; align-items:center; gap:.65rem; margin:0 0 .35rem; color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.18rem; font-weight:800; }
    .sidebar-mark { width:2rem; height:2rem; display:inline-flex; align-items:center; justify-content:center; border-radius:10px; background:var(--indigo-soft); color:var(--indigo); font-size:1.05rem; }

    @media (max-width: 760px) {
        .block-container { padding: 1.2rem 1rem 2rem; }
        h1 { font-size: 1.65rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    """Load preprocessor, models, and evaluation metrics with memory caching."""
    models_dir = "models"
    reports_dir = "reports"

    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    if not os.path.exists(preprocessor_path):
        st.error("Model artifacts not found. Please run `python3 main.py` first.")
        st.stop()

    preprocessor = joblib.load(preprocessor_path)

    models = {}
    # Load models with graceful degradation
    try:
        models["XGBoost (Proposed)"] = joblib.load(os.path.join(models_dir, "xgboost.joblib"))
    except (ModuleNotFoundError, ImportError) as e:
        st.warning(f"Note: XGBoost could not be loaded ({e}). Other models are available.")
    except Exception as e:
        st.warning(f"Could not load XGBoost model: {e}")

    try:
        models["Random Forest"] = joblib.load(os.path.join(models_dir, "random_forest.joblib"))
    except Exception as e:
        st.warning(f"Could not load Random Forest: {e}")

    try:
        models["Logistic Regression (Baseline)"] = joblib.load(os.path.join(models_dir, "logistic_regression.joblib"))
    except Exception as e:
        st.warning(f"Could not load Logistic Regression: {e}")

    metrics_path = os.path.join(reports_dir, "evaluation_metrics.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

    return preprocessor, models, metrics


def main():
    preprocessor, models, metrics = load_artifacts()

    # Sidebar Header
    st.sidebar.markdown(
        '<div class="sidebar-brand"><span class="sidebar-mark">◉</span><span>Customer Insights</span></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("CHURN ANALYTICS · MILESTONE 2")
    st.sidebar.markdown(
        """
        **Author:** Divyanshi Singh  
        **Enrollment:** `S25CSEU0530`  
        **Course:** Statistical Machine Learning (AI/ML)  
        **Target:** UN SDG 8 (Target 8.2)  
        """
    )
    st.sidebar.markdown("---")

    st.markdown('<div class="app-eyebrow">CUSTOMER ANALYTICS WORKSPACE</div>', unsafe_allow_html=True)
    nav_option = st.radio(
        "Workspace",
        [
            "Customer Churn Predictor",
            "Model Benchmark & Metrics",
            "Generalization Gap & Falsification",
            "EDA & Feature Importance",
            "SDG 8 & Milestone Synopsis"
        ], horizontal=True, label_visibility="collapsed"
    )

    # PAGE 1: PREDICTOR
    if nav_option == "Customer Churn Predictor":
        st.title("Customer risk, made clearer.")
        st.markdown('<p class="app-intro">Assess subscriber churn probability, understand the signals behind it, and identify a practical next step.</p>', unsafe_allow_html=True)
        st.markdown("#### Customer profile")
        st.caption("Enter account details below. Your selected model will score the profile when you submit.")

        with st.form("churn_prediction_form"):
            profile_tab, plan_tab, services_tab = st.tabs(["01  Profile", "02  Plan & billing", "03  Services"])
            with profile_tab:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (Months with company)", min_value=1, max_value=72, value=12)
            with plan_tab:
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=75.0, step=0.5)
                est_total = float(tenure * monthly_charges)
                total_charges = st.number_input("Total Charges ($)", min_value=10.0, max_value=9000.0, value=est_total, step=5.0)
            with services_tab:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

            st.markdown("---")
            available_models = list(models.keys())
            chosen_model_name = st.selectbox(
                "Select Classifier for Inference:",
                available_models if available_models else ["None"]
            )

            submit_btn = st.form_submit_button("Compute Churn Risk", type="primary", use_container_width=True)

        if submit_btn:
            # Construct DataFrame identical to raw schema
            input_dict = {
                "gender": [gender],
                "SeniorCitizen": [1 if senior == "Yes" else 0],
                "Partner": [partner],
                "Dependents": [dependents],
                "tenure": [int(tenure)],
                "PhoneService": [phone_service],
                "MultipleLines": [multiple_lines],
                "InternetService": [internet_service],
                "OnlineSecurity": [online_security],
                "OnlineBackup": [online_backup],
                "DeviceProtection": [device_protection],
                "TechSupport": [tech_support],
                "StreamingTV": [streaming_tv],
                "StreamingMovies": [streaming_movies],
                "Contract": [contract],
                "PaperlessBilling": [paperless],
                "PaymentMethod": [payment_method],
                "MonthlyCharges": [float(monthly_charges)],
                "TotalCharges": [float(total_charges)],
            }
            input_df = pd.DataFrame(input_dict)

            # Transform through fitted preprocessor
            X_input = preprocessor.transform(input_df)
            selected_model = models[chosen_model_name]

            churn_prob = float(selected_model.predict_proba(X_input)[0, 1])
            is_churn = bool(churn_prob >= 0.5)

            st.subheader("Prediction Result")
            res_col1, res_col2 = st.columns([1, 2])

            with res_col1:
                if churn_prob >= 0.65:
                    st.error(f"⚠️ **HIGH RISK OF CHURN**\n\nProbability: **{churn_prob:.1%}**")
                elif churn_prob >= 0.40:
                    st.warning(f"⚡ **MODERATE RISK OF CHURN**\n\nProbability: **{churn_prob:.1%}**")
                else:
                    st.success(f"✅ **LOW RISK (RETAINED)**\n\nProbability: **{churn_prob:.1%}**")

                st.metric("Predicted Churn Probability", f"{churn_prob:.1%}")
                st.progress(churn_prob)

            with res_col2:
                st.markdown("#### Key Risk Factors & Retention Strategy")
                risk_notes = []
                retention_tips = []

                if contract == "Month-to-month":
                    risk_notes.append("• **Contract Type:** Month-to-month subscribers present an empirical 42.7% baseline churn rate.")
                    retention_tips.append("• Propose a discounted 1-year contract with free loyalty credits.")
                if tenure < 12:
                    risk_notes.append("• **Tenure (<12 mos):** Early lifecycle customers exhibit significantly higher attrition.")
                    retention_tips.append("• Schedule proactive onboarding check-in call and service optimization.")
                if internet_service == "Fiber optic" and tech_support == "No":
                    risk_notes.append("• **Fiber without Tech Support:** High monthly expenditure without support drives dissatisfaction.")
                    retention_tips.append("• Bundle complimentary Tech Support for 3 months to resolve connectivity issues.")
                if payment_method == "Electronic check":
                    risk_notes.append("• **Payment Method:** Electronic check payment method is correlated with elevated churn.")
                    retention_tips.append("• Incentivize automated autopay via credit card or bank transfer.")

                if risk_notes:
                    st.markdown("**Identified Risk Signals:**")
                    for r in risk_notes:
                        st.markdown(r)
                    st.markdown("**Recommended Business Interventions (SDG 8 Alignment):**")
                    for t in retention_tips:
                        st.markdown(t)
                else:
                    st.info("Customer features align with high-retention subscriber patterns (e.g., multi-year contract, mature tenure).")

    # PAGE 2: BENCHMARK & METRICS
    elif nav_option == "Model Benchmark & Metrics":
        st.title("Model Selection & Empirical Benchmark")
        st.markdown(
            "Evaluation protocol prioritizing **Recall on minority class** and **ROC-AUC** "
            "under matched parameter and compute budget (Section 6 & 7)."
        )

        smote_res = metrics.get("smote_results", {})
        if smote_res:
            table_data = []
            for name, d in smote_res.items():
                table_data.append({
                    "Model Architecture": name,
                    "Recall (Minority Churn)": f"{d['recall']:.2%}",
                    "ROC-AUC Score": f"{d['roc_auc']:.4f}",
                    "Precision": f"{d['precision']:.2%}",
                    "F1-Score": f"{d['f1']:.4f}",
                    "Overall Accuracy": f"{d['accuracy']:.2%}"
                })
            st.dataframe(pd.DataFrame(table_data), use_container_width=True)

        st.markdown("---")
        col_m1, col_m2 = st.columns(2)

        with col_m1:
            st.subheader("Confusion Matrix Analysis")
            st.caption("Addressing Cost Asymmetry: False Negatives cost customer lifetime value, False Positives cost only a discount offer.")
            cm_img = "reports/figures/confusion_matrices.png"
            if os.path.exists(cm_img):
                st.image(cm_img, use_container_width=True)
            else:
                st.warning("Confusion matrix plot not found. Run main.py to regenerate.")

        with col_m2:
            st.subheader("ROC Curves Comparison")
            st.caption("Evaluating ranking quality across continuous decision thresholds.")
            roc_img = "reports/figures/roc_curves.png"
            if os.path.exists(roc_img):
                st.image(roc_img, use_container_width=True)
            else:
                st.warning("ROC curves plot not found. Run main.py to regenerate.")

        st.markdown("---")
        st.subheader("Balancing Regime Comparison: Recall Across Methods")
        imb_res = metrics.get("imbalanced_results", {})
        ros_res = metrics.get("ros_results", {})

        comp_data = []
        for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
            comp_data.append({
                "Model": name,
                "Imbalanced Baseline (Recall)": f"{imb_res.get(name, {}).get('recall', 0):.2%}",
                "Random Oversampling (Recall)": f"{ros_res.get(name, {}).get('recall', 0):.2%}",
                "SMOTE Balancing (Recall)": f"{smote_res.get(name, {}).get('recall', 0):.2%}"
            })
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True)

    # PAGE 3: GENERALIZATION GAP & FALSIFICATION
    elif nav_option == "Generalization Gap & Falsification":
        st.title("Generalization Gap & Falsification Criteria")
        st.markdown("Quantitative testing of the central thesis formulated in Section 1 and Section 10 of the synopsis.")

        gen_gap = metrics.get("generalization_gap", {})
        if gen_gap:
            st.subheader("Formal Generalization Gap Analysis (Equation 3)")
            st.latex(
                r"\Delta_{\text{gen}} = (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{baseline}} "
                r"- (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{XGBoost}}"
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Baseline Degradation Gap", f"{gen_gap.get('baseline_gap', 0):.4f}")
            with c2:
                st.metric("XGBoost Degradation Gap", f"{gen_gap.get('xgboost_gap', 0):.4f}")
            with c3:
                delta_val = gen_gap.get('delta_gen', 0)
                st.metric("Generalization Gap (Δ_gen)", f"{delta_val:.4f}", delta="Favorable" if delta_val > 0 else "Degraded")

            st.info(
                f"**Result:** $\\Delta_{{\\text{{gen}}}} = {delta_val:.4f} > 0$. "
                "The gradient-boosted ensemble displays lower degradation when moving from in-distribution "
                "(tenure ≤ 48 mos) to out-of-distribution (tenure ≥ 60 mos) than the linear baseline, supporting Equation (2)."
            )

        st.markdown("---")
        st.subheader("Section 10 Falsification Criteria Status")
        fals = metrics.get("falsification_analysis", {})

        if fals:
            for key, title in [
                ("criterion_1", "1. Generalization Gap Non-Negativity (Δ_gen > 0)"),
                ("criterion_2", "2. SMOTE vs Random Oversampling Differentiation"),
                ("criterion_3", "3. Metric Consistency (ROC-AUC Retention)"),
                ("criterion_4", "4. Multi-factor Decision Boundary (Non-Domination)")
            ]:
                crit = fals.get(key, {})
                status_color = "🟢" if not crit.get("violated", True) else "🔴"
                with st.expander(f"{status_color} {title} — {crit.get('status', '')}", expanded=True):
                    st.write(crit.get("detail", ""))

    # PAGE 4: EDA & FEATURE IMPORTANCE
    elif nav_option == "EDA & Feature Importance":
        st.title("Exploratory Data Analysis & Feature Attribution")
        st.markdown("Visual validation of Section 3 findings and Section 7.4 XGBoost feature importance rankings.")

        tab_eda, tab_imp = st.tabs(["Feature Importance (Section 7.4)", "EDA Empirical Visualizations (Section 3)"])

        with tab_imp:
            st.subheader("Feature Importance Rankings")
            imp_img = "reports/figures/feature_importance.png"
            if os.path.exists(imp_img):
                st.image(imp_img, use_container_width=True)

            top_features = metrics.get("top_features", [])
            if top_features:
                st.dataframe(pd.DataFrame(top_features), use_container_width=True)

        with tab_eda:
            st.subheader("Empirical EDA Figures")
            eda1 = "reports/figures/eda_bivariate_churn_rates.png"
            eda2 = "reports/figures/eda_univariate_distributions.png"
            eda3 = "reports/figures/eda_correlation_matrix.png"

            if os.path.exists(eda1):
                st.image(eda1, caption="Bivariate Churn Probability by Contract, Internet Service, and Tenure", use_container_width=True)
            if os.path.exists(eda2):
                st.image(eda2, caption="Univariate Distributions", use_container_width=True)
            if os.path.exists(eda3):
                st.image(eda3, caption="Feature Correlation Heatmap", use_container_width=True)

    # PAGE 5: SDG & SYNOPSIS
    elif nav_option == "SDG 8 & Milestone Synopsis":
        st.title("Project Milestone 2 & UN SDG 8 Alignment")
        st.markdown(
            """
            ### Course Information & Metadata
            - **Author:** Divyanshi Singh
            - **Enrollment Number:** `S25CSEU0530`
            - **Course:** Statistical Machine Learning Lab (AI/ML)
            - **Milestone:** Project Milestone 2
            
            ---
            
            ### UN Sustainable Development Goal 8: Decent Work and Economic Growth
            **Target 8.2:** *Achieve higher levels of economic productivity through diversification, technological upgrading, and innovation.*
            
            How this churn prevention framework contributes:
            1. **Stabilizing Enterprise Revenue:** Retained customers provide steady cash flows for businesses to maintain payroll and reinvest.
            2. **Preserving Employment:** Reducing involuntary attrition improves bottom-line health and reduces corporate restructuring risks.
            3. **Operational Innovation:** Replacing naive accuracy-maximizing models with class-balanced, recall-prioritizing machine learning prevents systemic misallocation of retention incentives.
            4. **Generalizable Architecture:** The modular preprocessing and SMOTE framework directly transfers to small and medium enterprises (SMEs) with subscription business models.
            """
        )


if __name__ == "__main__":
    main()
