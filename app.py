import os

import joblib
import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def typical_customer():
    df = pd.read_csv("data/churn.csv")
    typical = df.mode().iloc[0].to_dict()
    typical["tenure"] = float(df["tenure"].median())
    typical["MonthlyCharges"] = float(df["MonthlyCharges"].median())
    return typical


def explain(customer, score):
    typical = typical_customer()
    columns = ["Contract", "tenure", "MonthlyCharges", "PaymentMethod",
               "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]
    if customer["InternetService"] != "No":
        columns += ["InternetService", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

    effects = {}
    for column in columns:
        value = typical[column]
        if value in ("No internet service", "No") and column == "InternetService":
            continue
        if value == "No internet service":
            value = "No"
        other = {**customer, column: value}
        if column in ("tenure", "MonthlyCharges"):
            other["TotalCharges"] = other["tenure"] * other["MonthlyCharges"]
        if other[column] != customer[column]:
            new = model.predict_proba(pd.DataFrame([other]))[0, 1]
            effects[f"{column} = {customer[column]}"] = (score - new) * 100
    return pd.Series(effects, dtype=float)


model = load_model()
v = {}

st.title("📊 Customer Churn Predictor")
st.caption("Enter the customer's details, then click Predict.")


def yes_no(label, column, box):
    v[column] = box.radio(label, ["No", "Yes"], horizontal=True)


customer, services, billing = st.tabs(["👤 Customer", "🌐 Services", "💳 Billing"])

with customer:
    left, right = st.columns(2)
    v["gender"] = left.radio("Gender", ["Female", "Male"], horizontal=True)
    v["SeniorCitizen"] = int(left.toggle("Senior citizen"))
    yes_no("Has a partner", "Partner", right)
    yes_no("Has dependents", "Dependents", right)
    v["tenure"] = st.slider("Months with the company", 0, 72, 12)

with services:
    left, right = st.columns(2)
    yes_no("Phone service", "PhoneService", left)
    if v["PhoneService"] == "Yes":
        yes_no("Multiple lines", "MultipleLines", left)
    else:
        v["MultipleLines"] = "No phone service"
    v["InternetService"] = right.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

    extras = {
        "OnlineSecurity": "Online security",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
    }
    if v["InternetService"] == "No":
        v.update({column: "No internet service" for column in extras})
        st.info("Internet add-ons don't apply without internet service.")
    else:
        boxes = st.columns(3)
        for i, (column, label) in enumerate(extras.items()):
            yes_no(label, column, boxes[i % 3])

with billing:
    left, right = st.columns(2)
    v["Contract"] = left.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    v["PaymentMethod"] = right.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    yes_no("Paperless billing", "PaperlessBilling", left)
    v["MonthlyCharges"] = right.number_input("Monthly charges", 0.0, 200.0, 70.0, 5.0)
    v["TotalCharges"] = st.number_input(
        "Total charges", 0.0, 20000.0, float(v["tenure"] * v["MonthlyCharges"]), 50.0)

st.divider()

if st.button("🔍 Predict churn risk", type="primary", use_container_width=True):
    score = float(model.predict_proba(pd.DataFrame([v]))[0, 1])
    left, right = st.columns([1, 2])
    left.metric("Risk score", f"{score * 100:.0f} / 100")
    right.progress(score)
    if score >= 0.5:
        right.error("⚠️ Likely to leave")
    else:
        right.success("✅ Likely to stay")

    ideas = []
    if v["Contract"] == "Month-to-month":
        ideas.append("Offer a discount for a one or two year contract.")
    if v["TechSupport"] == "No":
        ideas.append("Offer a free trial of tech support.")
    if v["PaymentMethod"] == "Electronic check":
        ideas.append("Encourage automatic payment.")
    if score >= 0.5 and ideas:
        st.subheader("Ideas to try")
        for idea in ideas:
            st.markdown(f"- {idea}")

    st.subheader("Why this score?")
    effects = explain(v, score)
    effects = effects[effects.abs() >= 1].sort_values(key=abs, ascending=False).head(6)
    if effects.empty:
        st.write("No single detail changes the score by much.")
    for name, points in effects.items():
        arrow = "🔺 raises" if points > 0 else "🔻 lowers"
        st.markdown(f"- **{name}** {arrow} the score by about {abs(points):.0f} points")
    st.caption("Each detail is compared with a typical customer, one at a time. "
               "The points don't add up to the score and don't show cause.")

# ---------- Chatbot ----------
st.divider()
st.subheader("💬 Ask about this customer")

api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    st.info("Set NVIDIA_API_KEY to turn on the chatbot.")
    st.stop()

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
current = float(model.predict_proba(pd.DataFrame([v]))[0, 1])

system = f"""You are a helper inside a customer churn prediction app.
Answer briefly in simple English. Only discuss churn, this customer and this model.
Current customer: {v}
Model risk score: {current * 100:.0f} out of 100 (not a true probability).
Model: Random Forest; on the test set, churn recall 0.79 and precision 0.53.
Churn rates in the data: month-to-month 42.7%, two year 2.8%,
electronic check 45.3%, no tech support 41.6%, fiber optic 41.9%.
These are patterns, not proven causes. You don't know why the model gave this
particular score, so say so if asked."""

history = st.session_state.setdefault("history", [])
if history and st.button("Clear chat"):
    history.clear()

for message in history:
    st.chat_message(message["role"]).write(message["content"])

question = st.chat_input("e.g. How can we keep this customer?")
if question:
    st.chat_message("user").write(question)
    messages = [{"role": "system", "content": system}, *history[-6:],
                {"role": "user", "content": question}]
    try:
        with st.spinner("Thinking..."):
            reply = client.chat.completions.create(
                model="nvidia/nemotron-3-super-120b-a12b",
                messages=messages, temperature=0.3, max_tokens=2048)
        answer = reply.choices[0].message.content or "No answer received. Please try again."
    except Exception as error:
        st.error(f"Chatbot error: {error}")
    else:
        st.chat_message("assistant").write(answer)
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer}]