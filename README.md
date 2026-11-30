# Customer Churn Prediction

## Project Overview
This project predicts whether a telecom customer is likely to leave the company (churn) using Machine Learning.

The application is built using Python, Scikit-learn and Streamlit.

## Machine Learning Algorithm
- Logistic Regression
- StandardScaler
- One-Hot Encoding

## Dataset
IBM Telco Customer Churn Dataset

- Total Records: 7043
- Original Features: 19
- Encoded Features: 30

## Project Features
- Customer information input form
- Categorical data encoding
- Feature scaling
- Customer churn prediction
- Churn probability
- Stay probability
- Interactive Streamlit application

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
├── app.py
├── churn_model.pkl
├── churn_scaler.pkl
├── model_columns.pkl
├── category_levels.pkl
├── requirements.txt
└── README.md
```

## How to Run the Project

1. Clone the repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

4. Open the local URL displayed in the terminal.

## Model Performance

The Logistic Regression model was trained using balanced class weights.

- Accuracy: Approximately 74.73%
- Churn Recall: Approximately 82%
- ROC-AUC: Approximately 0.862

## Author
ABHISHEK KAMALWAL
