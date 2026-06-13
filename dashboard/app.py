import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.metric-box {
    background-color: #1E293B;
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.pkl"

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Dashboard")

st.sidebar.info("""
Customer Churn Prediction System

Technologies:
- Python
- Pandas
- Scikit-Learn
- Random Forest
- Streamlit
""")

st.sidebar.metric(
    label="Model Accuracy",
    value="79.3%"
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📊 Customer Churn Prediction Dashboard")

st.markdown("""
Predict whether a customer is likely to churn using a Machine Learning model.
""")

# --------------------------------------------------
# INPUTS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        [0, 1]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        [0, 1]
    )

    dependents = st.selectbox(
        "Dependents",
        [0, 1]
    )

    tenure = st.slider(
        "Tenure",
        0,
        72,
        12
    )

    phone_service = st.selectbox(
        "Phone Service",
        [0, 1]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        [0, 1]
    )

    internet_service = st.selectbox(
        "Internet Service",
        [0, 1, 2]
    )

    online_security = st.selectbox(
        "Online Security",
        [0, 1, 2]
    )

    online_backup = st.selectbox(
        "Online Backup",
        [0, 1, 2]
    )

with col2:

    device_protection = st.selectbox(
        "Device Protection",
        [0, 1, 2]
    )

    tech_support = st.selectbox(
        "Tech Support",
        [0, 1, 2]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        [0, 1, 2]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        [0, 1, 2]
    )

    contract = st.selectbox(
        "Contract",
        [0, 1, 2]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        [0, 1]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [0, 1, 2, 3]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        value=1000.0
    )

    avg_monthly_spend = st.number_input(
        "Average Monthly Spend",
        value=80.0
    )

    tenure_group = st.selectbox(
        "Tenure Group",
        [0, 1, 2, 3]
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🚀 Predict Churn"):

    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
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
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges],
        "AvgMonthlySpend": [avg_monthly_spend],
        "TenureGroup": [tenure_group]
    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    st.subheader("📈 Prediction Result")

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric(
            "Churn Probability",
            f"{probability*100:.2f}%"
        )

    with metric2:
        st.metric(
            "Stay Probability",
            f"{(1-probability)*100:.2f}%"
        )

    st.progress(float(probability))

    # Risk Level

    if probability < 0.30:
        st.success("🟢 Low Risk Customer")

    elif probability < 0.60:
        st.warning("🟡 Medium Risk Customer")

    else:
        st.error("🔴 High Risk Customer")

    # Prediction

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")

    else:
        st.success("✅ Customer is likely to Stay")

    # --------------------------------------------------
    # CUSTOMER SUMMARY
    # --------------------------------------------------

    with st.expander("📋 Customer Summary"):
        st.dataframe(input_data)

    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    if hasattr(model, "feature_importances_"):

        st.subheader("📊 Top Factors Affecting Churn")

        importance_df = pd.DataFrame({
            "Feature": input_data.columns,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.barh(
            importance_df["Feature"],
            importance_df["Importance"]
        )

        ax.invert_yaxis()

        st.pyplot(fig)

    # --------------------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------------------

    report = pd.DataFrame({
        "Prediction": [
            "Churn" if prediction == 1 else "Stay"
        ],
        "Churn Probability": [
            round(probability * 100, 2)
        ]
    })

    st.download_button(
        label="📥 Download Prediction Report",
        data=report.to_csv(index=False),
        file_name="prediction_report.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # HISTORY
    # --------------------------------------------------

    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Prediction":
            "Churn" if prediction == 1 else "Stay",
        "Probability":
            round(probability * 100, 2)
    })

    st.subheader("🕒 Prediction History")

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )