import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load('churn_model.pkl')
scaler = joblib.load('churn_scaler.pkl')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Application title
st.title("📊 Customer Churn Prediction")

st.write(
    "Enter customer details below to predict "
    "whether the customer is likely to churn."
)

# Customer input form
st.header("Customer Information")

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

senior_citizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.slider(
    "Tenure (Months)",
    0, 72, 12
)

phone_service = st.selectbox(
    "Phone Service",
    ["Yes", "No"]
)

multiple_lines = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device_protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

st.write("Customer information form created successfully!")

customer_data = {
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges
}

# Convert dictionary into DataFrame
input_df = pd.DataFrame([customer_data])

st.subheader("Customer Input Preview")
st.dataframe(input_df)

# Load preprocessing information
model_columns = joblib.load('model_columns.pkl')
category_levels = joblib.load('category_levels.pkl')

# Convert categorical columns into the same categories
# used during model training
for col, categories in category_levels.items():
    input_df[col] = pd.Categorical(
        input_df[col],
        categories=categories
    )

# Apply One-Hot Encoding
input_encoded = pd.get_dummies(
    input_df,
    columns=list(category_levels.keys()),
    drop_first=True,
    dtype=int
)

# Align columns with training data
input_encoded = input_encoded.reindex(
    columns=model_columns,
    fill_value=0
)

st.subheader("Encoded Customer Data")
st.dataframe(input_encoded)

st.write("Total encoded columns:", input_encoded.shape[1])

# Scale the encoded customer data
input_scaled = scaler.transform(input_encoded)

st.subheader("Scaled Customer Data")
st.dataframe(input_scaled)

st.success("Customer data scaled successfully!")

# Prediction button
if st.button("Predict Customer Churn"):

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    churn_probability = probability[0][1] * 100
    stay_probability = probability[0][0] * 100

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("Customer is likely to Churn!")
    else:
        st.success("Customer is likely to Stay!")

    st.metric(
        "Churn Probability",
        f"{churn_probability:.2f}%"
    )

    st.metric(
        "Stay Probability",
        f"{stay_probability:.2f}%"
    )

    # Sidebar
st.sidebar.title("About Project")

st.sidebar.write(
    """
    **Customer Churn Prediction**

    This application uses Machine Learning
    to predict whether a customer is likely
    to leave the company.

    **Algorithm:** Logistic Regression

    **Dataset:** IBM Telco Customer Churn
    """
)

st.sidebar.info(
    "Developed using Python, Scikit-learn and Streamlit."
)