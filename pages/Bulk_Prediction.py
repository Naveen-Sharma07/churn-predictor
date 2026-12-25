import joblib
import pandas as pd
import streamlit as st

st.title("📁 Bulk Prediction")
st.write("Upload a CSV of customers to rank them by churn risk.")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()
needed = list(model.feature_names_in_)

sample = pd.read_csv("data/churn.csv").drop(columns="Churn").head(20)
st.download_button("Download a sample CSV", sample.to_csv(index=False),
                   "sample_customers.csv", "text/csv")

file = st.file_uploader("Upload CSV", type="csv")
if file is None:
    st.stop()

try:
    df = pd.read_csv(file)
except Exception as error:
    st.error(f"Could not read this file: {error}")
    st.stop()

missing = [c for c in needed if c not in df.columns]
if missing:
    st.error("Missing columns: " + ", ".join(missing))
    st.stop()
if df.empty:
    st.error("The file has no rows.")
    st.stop()

X = df[needed].copy()
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
for column in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
    X[column] = pd.to_numeric(X[column], errors="coerce")

bad = X.isna().any(axis=1)
if bad.any():
    st.warning(f"Skipped {bad.sum()} rows with empty or invalid values.")
if bad.all():
    st.stop()

result = df[~bad].copy()
result.insert(0, "RiskScore", (model.predict_proba(X[~bad])[:, 1] * 100).round().astype(int))
result = result.sort_values("RiskScore", ascending=False)

left, right = st.columns(2)
left.metric("Customers scored", len(result))
right.metric("Flagged as likely to leave", int((result["RiskScore"] >= 50).sum()))

st.dataframe(result, hide_index=True)
st.download_button("⬇️ Download ranked results", result.to_csv(index=False),
                   "churn_risk_results.csv", "text/csv")
