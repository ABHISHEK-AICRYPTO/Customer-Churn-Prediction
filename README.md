# 📊 Customer Churn Prediction

A Machine Learning web application that predicts whether a telecom customer is likely to leave the company (Churn) or continue using its services (Stay).

The project uses **Logistic Regression** to predict customer churn and provides churn probability, visualizations, and business recommendations through an interactive Streamlit dashboard.

## 🚀 Live Demo

👉 [Click here to try Customer Churn Prediction](https://customer-churn-prediction-i6iuibzqom4mca9b5bqyj2.streamlit.app/)

## 🎯 Project Objectives

- Predict whether a customer is likely to churn.
- Calculate churn and stay probabilities.
- Identify customers who may need attention.
- Provide business recommendations to help reduce customer churn.

## ✨ Features

- Interactive customer information form.
- Customer churn prediction using Machine Learning.
- Churn and stay probability percentages.
- Customer churn risk classification (Low, Medium, High).
- Business recommendations based on churn risk.
- Interactive pie chart and bar chart.
- Customer data processing and visualization.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- Streamlit
- Plotly
- Joblib

## 📂 Dataset

**IBM Telco Customer Churn Dataset**

- Total Records: 7,043
- Original Columns: 21
- Target Variable: Churn
- Target Classes: Yes and No

The dataset contains customer information such as tenure, contract type, internet service, payment method, monthly charges, and total charges.

## ⚙️ Machine Learning Workflow

1. Data Loading
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Categorical Feature Encoding
5. Train-Test Split
6. Feature Scaling using StandardScaler
7. Model Training using Logistic Regression
8. Model Evaluation
9. Model Saving using Joblib
10. Streamlit Web Application Deployment

## 📈 Model Performance

The project uses a balanced Logistic Regression model.

| Metric | Score |
|---|---:|
| Accuracy | 74.73% |
| Churn Recall | 82% |
| ROC-AUC | 0.8619 |

**Confusion Matrix:**

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 746 | 290 |
| Actual Yes | 66 | 307 |

## 📁 Project Files

- `app.py` – Streamlit web application
- `Customer_Churn_Prediction.ipynb` – Jupyter Notebook for data analysis, preprocessing, model training and evaluation
- `churn_model.pkl` – Trained Machine Learning model
- `churn_scaler.pkl` – StandardScaler object
- `model_columns.pkl` – Encoded feature columns
- `category_levels.pkl` – Categorical feature levels
- `requirements.txt` – Project dependencies
- `README.md` – Project documentation

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/ABHISHEK-AICRYPTO/Customer-Churn-Prediction.git
```

Navigate to the project folder:

```bash
cd Customer-Churn-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 👨‍💻 Author

**Abhishek Kamalwal**

BCA – Artificial Intelligence & Data Science

---

⭐ If you find this project useful, consider giving it a star!
