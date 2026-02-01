import streamlit as st
import pandas as pd
import pickle
import joblib

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Loan Intelligence System",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Intelligence System")
st.caption("Loan Approval + Loan Fraud Detection (Single Platform)")

# --------------------------------------------------
# Load Models
# --------------------------------------------------
@st.cache_resource
def load_loan_approval_model():
    with open("loan_pipeline.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_fraud_model():
    return joblib.load("loan_fraud_xgb_pipeline.pkl")

loan_model = load_loan_approval_model()
fraud_model = load_fraud_model()

FRAUD_THRESHOLD = 0.35

# --------------------------------------------------
# Tabs
# --------------------------------------------------
tab1, tab2 = st.tabs(["✅ Loan Approval Prediction", "🚨 Loan Fraud Detection"])

# ==================================================
# TAB 1 : LOAN APPROVAL
# ==================================================
with tab1:
    st.header("📋 Loan Approval Prediction")

    no_of_dependents = st.number_input("Number of Dependents", min_value=0, step=1)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income_annum = st.number_input("Annual Income", min_value=0)
    loan_amount = st.number_input("Loan Amount", min_value=0)
    loan_term = st.number_input("Loan Term (Years)", min_value=1)
    cibil_score = st.number_input("CIBIL Score", min_value=300, max_value=900)
    residential_assets_value = st.number_input("Residential Assets Value", min_value=0)
    commercial_assets_value = st.number_input("Commercial Assets Value", min_value=0)
    luxury_assets_value = st.number_input("Luxury Assets Value", min_value=0)
    bank_asset_value = st.number_input("Bank Asset Value", min_value=0)

    if st.button("✅ Predict Loan Approval"):
        input_df = pd.DataFrame([{
            "no_of_dependents": no_of_dependents,
            "education": education,
            "self_employed": self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets_value,
            "commercial_assets_value": commercial_assets_value,
            "luxury_assets_value": luxury_assets_value,
            "bank_asset_value": bank_asset_value
        }])

        prediction = loan_model.predict(input_df)[0]
        probability = loan_model.predict_proba(input_df)[0][1]

        st.markdown("---")
        if prediction == 1:
            st.success(f"✅ Loan Approved (Confidence: {probability*100:.2f}%)")
        else:
            st.error(f"❌ Loan Rejected (Risk: {(1-probability)*100:.2f}%)")

# ==================================================
# TAB 2 : LOAN FRAUD
# ==================================================
with tab2:
    st.header("🚨 Loan Fraud Detection")

    institution = st.selectbox(
        "Institution",
        ["Axis", "HDFC", "ICICI", "SBI", "Kotak", "Bajaj Finance"]
    )

    loan_type = st.selectbox(
        "Loan Type",
        ["Home", "Car", "Personal", "Education"]
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=50000,
        max_value=2000000,
        step=10000
    )

    session_duration = st.slider(
        "Session Duration (seconds)",
        30.0, 600.0, 200.0
    )

    time_between_apps = st.slider(
        "Time Between Applications (seconds)",
        0.0, 100000.0, 30000.0
    )

    device_change_rate = st.slider(
        "Device Change Rate",
        0.0, 1.0, 0.1
    )

    application_frequency = st.slider(
        "Application Frequency",
        0, 10, 1
    )

    browser_fingerprint_change = st.slider(
        "Browser Fingerprint Change",
        0.0, 1.0, 0.1
    )

    ip_region_mismatch = st.selectbox("IP Region Mismatch", [0, 1])
    geo_location_consistency = st.selectbox("Geo Location Consistency", [0, 1])
    previous_defaults = st.selectbox("Previous Defaults", [0, 1, 2, 3])

    if st.button("🔍 Predict Fraud Risk"):
        input_data = pd.DataFrame([{
            "ip_region_mismatch": ip_region_mismatch,
            "device_change_rate": device_change_rate,
            "application_frequency": application_frequency,
            "loan_amount": loan_amount,
            "institution": institution,
            "loan_type": loan_type,
            "session_duration": session_duration,
            "geo_location_consistency": geo_location_consistency,
            "previous_defaults": previous_defaults,
            "time_between_apps": time_between_apps,
            "browser_fingerprint_change": browser_fingerprint_change
        }])

        fraud_prob = fraud_model.predict_proba(input_data)[0][1]

        st.markdown("---")
        st.metric("Fraud Probability", f"{fraud_prob:.2%}")

        if fraud_prob >= FRAUD_THRESHOLD:
            st.error("🚨 High Fraud Risk — Manual Review Required")
        elif fraud_prob >= 0.20:
            st.warning("⚠️ Medium Fraud Risk")
        else:
            st.success("✅ Low Fraud Risk")

        st.caption(f"Threshold used: {FRAUD_THRESHOLD}")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption("End-to-End Loan Intelligence System | Streamlit + ML")
