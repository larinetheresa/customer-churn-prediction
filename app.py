
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
artifact = joblib.load("customer_churn_model.pkl")
model = artifact["model"]
threshold = artifact["threshold"]

# -------------------------------
# HEADER
# -------------------------------
st.title("📊 Customer Churn Analytics")
st.caption("AI-powered telecom customer retention and churn prediction")

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Churn Prediction", "About Project"]
)

st.sidebar.divider()
st.sidebar.info(
    "Model: XGBoost\n\n"
    "Classification threshold: 0.30"
)

# -------------------------------
# PREDICTION PAGE
# -------------------------------
if page == "Churn Prediction":

    st.subheader("Customer Information")
    st.write("Enter customer details to estimate churn probability.")

    with st.form("customer_form"):

        st.markdown("### Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

        with col2:
            SeniorCitizen = st.selectbox(
                "Senior Citizen", [0, 1],
                format_func=lambda x: "Yes" if x else "No"
            )

        with col3:
            Partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

        Dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        st.divider()
        st.markdown("### Account Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            tenure = st.number_input(
                "Tenure (Months)", 0, 72, 12
            )

        with col2:
            Contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        with col3:
            PaperlessBilling = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        st.divider()
        st.markdown("### Services")

        col1, col2 = st.columns(2)

        with col1:
            PhoneService = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            MultipleLines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            InternetService = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            OnlineSecurity = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            OnlineBackup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            DeviceProtection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            TechSupport = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            StreamingTV = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            StreamingMovies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()
        st.markdown("### Billing Information")

        col1, col2 = st.columns(2)

        with col1:
            MonthlyCharges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        with col2:
            TotalCharges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # -------------------------------
    # PREDICTION
    # -------------------------------
    if submitted:

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }])

        probability = model.predict_proba(
            customer_data
        )[0][1]

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Classification Threshold",
                f"{threshold * 100:.0f}%"
            )

        st.progress(float(probability))

        if prediction == 1:

            st.error("⚠️ Customer is predicted to churn")

            if probability >= 0.70:
                risk = "High"
                st.markdown("### High Churn Risk")
            else:
                risk = "Elevated"
                st.markdown("### Elevated Churn Risk")

            st.markdown("### Recommended Retention Actions")

            st.write("- Contact the customer proactively.")
            st.write("- Review pricing and available discounts.")
            st.write("- Offer suitable contract options.")
            st.write("- Understand the customer's service concerns.")

        else:

            risk = "Low"
            st.success("✅ Customer is predicted to stay")
            st.markdown("### Low Churn Risk")
            st.write("Continue regular customer engagement.")

        st.caption(
            f"Prediction: {'Yes' if prediction else 'No'} | "
            f"Risk category: {risk}"
        )

# -------------------------------
# ABOUT PROJECT
# -------------------------------
elif page == "About Project":

    st.subheader("About This Project")

    st.write(
        "This project predicts telecom customer churn "
        "using machine learning."
    )

    st.markdown("""
    **Dataset:** IBM Telco Customer Churn

    **Final Model:** XGBoost Classifier

    **Selected Threshold:** 0.30

    **Technologies:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    """)
