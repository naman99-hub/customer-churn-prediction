# Customer Churn Prediction System

## Overview
A Machine Learning project that predicts whether a customer is likely to churn based on customer demographics, subscription details, and billing information.

## Features
- Customer churn prediction
- Churn probability score
- Stay probability score
- Risk categorization
- Feature importance visualization
- Interactive Streamlit dashboard

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-Learn
- Random Forest Classifier
- Matplotlib
- Streamlit
- Joblib

## Project Structure

Customer Churn Prediction/
│
├── dashboard/
│ └── app.py
│
├── models/
│ └── customer_churn_model.pkl
│
├── notebooks/
│ ├── 01_data_understanding.ipynb
│ ├── 02_data_cleaning.ipynb
│ ├── 03_feature_engineering.ipynb
│ ├── 04_model_building.ipynb
│ └── 05_model_saving.ipynb
│
├── dashboard_screenshot.png
├── README.md

## Model Performance

Random Forest Accuracy: 79.3%

## How to Run

```bash
streamlit run dashboard/app.py
```

## Author

Naman Singh
BSc Information Technology