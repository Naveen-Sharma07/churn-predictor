## Features
- Enter customer details and get a churn risk score
- See which details raise or lower the score
- Upload a CSV to rank many customers by churn risk
- View the confusion matrix and feature importance
- Simple retention suggestions for customers at high risk
- Chatbot for questions about the customer (uses NVIDIA Nemotron)
# Customer Churn Predictor

A Streamlit app that estimates how likely a telecom customer is to leave.

**Live demo:** https://churn-predictor-hjy2mkjgajb3dyqgnpowrv.streamlit.app/

## Features
- Enter customer details and get a churn risk score
- Simple retention suggestions for customers at high risk
- Chatbot for questions about the customer (uses NVIDIA Nemotron)

## Data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle: 7,043 customers, 21 columns.

## Key findings
- Month-to-month customers churn far more (42.7%) than two-year customers (2.8%).
- Customers paying by electronic check have the highest churn (45.3%).
- Customers who left had a shorter average tenure (18 vs 37.6 months) and higher monthly charges (74.4 vs 61.3).

## Model results (churn class, 20% test set)
| Model | Recall | Precision | F1 |
|---|---|---|---|
| Logistic Regression | 0.56 | 0.66 | 0.60 |
| Logistic Regression (balanced) | 0.78 | 0.50 | 0.61 |
| Random Forest (balanced, used in app) | 0.79 | 0.53 | 0.63 |

## Tech stack
Python, Pandas, scikit-learn, Streamlit

## Run locally (Windows)
```powershell
git clone https://github.com/Naveen-Sharma07/churn-predictor.git
cd churn-predictor
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```
To use the chatbot, set `$env:NVIDIA_API_KEY` before running the app.

## Limitations
- The risk score is not a true probability, because the classes are balanced during training.
- Results come from a single train/test split.
- Findings show patterns, not proven causes.
- Retention suggestions are simple rules that have not been tested.
- Upload a CSV to rank many customers by churn risk, and view model performance
