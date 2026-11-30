import streamlit as st
import pandas as pd
import joblib
import plotly.express as px


# Load trained model and scaler
model = joblib.load('churn_model.pkl')
scaler = joblib.load('churn_scaler.pkl')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# Custom Dashboard Styling
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    h1 {
        color: #173B67;
        font-weight: 800;
    }

    h2, h3 {
        color: #24527A;
    }

    div.stButton > button {
        background-color: #1769AA;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 25px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #0D4778;
        color: white;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }

    [data-testid="stSidebar"] {
        background-color: #EAF0F8;
    }
</style>
""", unsafe_allow_html=True)


# Application title
st.title("📊 Customer Churn Prediction")

st.write(
    "Enter customer details below to predict "
    "whether the customer is likely to churn."
)

# Customer input form
st.header("Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=1000.0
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

with st.expander("👤 View Customer Input Details"):
    st.dataframe(input_df, use_container_width=True)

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

with st.expander("View Encoded Customer Data"):
    st.dataframe(input_encoded)
    st.write("Total encoded columns:", input_encoded.shape[1])

# Scale the encoded customer data
input_scaled = scaler.transform(input_encoded)

with st.expander("View Scaled Customer Data"):
    st.dataframe(input_scaled)

st.success("Customer data processed successfully!")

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

    # Display probabilities in two columns
    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric(
            "🔴 Churn Probability",
            f"{churn_probability:.2f}%"
        )

    with metric2:
        st.metric(
            "🟢 Stay Probability",
            f"{stay_probability:.2f}%"
        )
        # Churn Risk Progress Bar
    st.subheader("Customer Churn Risk Level")

    st.progress(int(churn_probability))

    if churn_probability >= 70:
        st.error("High Risk: Customer may leave soon!")
    elif churn_probability >= 40:
        st.warning("Medium Risk: Customer needs attention.")
    else:
        st.success("Low Risk: Customer is likely to stay.")
          # Customer Retention Recommendation
    st.subheader("💡 Business Recommendation")

    if churn_probability >= 70:
        st.error(
            "High Priority: Offer special discounts, "
            "personalized plans and customer support."
        )

    elif churn_probability >= 40:
        st.warning(
            "Medium Priority: Contact the customer, "
            "understand their concerns and offer suitable plans."
        )

    else:
        st.success(
            "Low Priority: Maintain customer satisfaction "
            "and provide loyalty benefits."
        )  
        # Customer Churn Analysis Graphs
    st.subheader("📊 Customer Churn Analysis")

    chart_data = pd.DataFrame({
        "Status": ["Churn", "Stay"],
        "Probability": [
            churn_probability,
            stay_probability
        ]
    })

    
    # Arrange graphs in two columns
    graph1, graph2 = st.columns(2)

    # Pie Chart
    with graph1:
        fig_pie = px.pie(
            chart_data,
            names="Status",
            values="Probability",
            title="Churn vs Stay Probability",
            hole=0.5,
            color="Status",
            color_discrete_map={
                "Churn": "#E74C3C",
                "Stay": "#2ECC71"
            }
    )

        st.plotly_chart(
        fig_pie,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # Bar Chart
    with graph2:
        fig_bar = px.bar(
            chart_data,
            x="Status",
            y="Probability",
            color="Status",
            title="Customer Churn Probability",
            text="Probability",
            color_discrete_map={
                "Churn": "#E74C3C",
                "Stay": "#2ECC71"
            },
        )

        st.plotly_chart(
    fig_bar,
    use_container_width=True,
    config={"displayModeBar": False}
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
