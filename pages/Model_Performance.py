import joblib
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

st.title("📈 Model Performance")


@st.cache_data
def evaluate():
    model = joblib.load("model.joblib")
    df = pd.read_csv("data/churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Same split as train.py, so the model has not seen these rows
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pred = model.predict(X_test)
    result = permutation_importance(
        model, X_test, y_test, scoring="f1", n_repeats=5, random_state=42)
    importance = pd.Series(result.importances_mean, index=X.columns)
    return (recall_score(y_test, pred), precision_score(y_test, pred),
            confusion_matrix(y_test, pred), importance.nlargest(10))


with st.spinner("Evaluating the model..."):
    recall, precision, matrix, importance = evaluate()

left, right = st.columns(2)
left.metric("Churn recall", f"{recall:.2f}")
right.metric("Churn precision", f"{precision:.2f}")

st.subheader("Confusion matrix")
st.table(pd.DataFrame(matrix,
                      index=["Actually stayed", "Actually left"],
                      columns=["Predicted stay", "Predicted leave"]))

st.subheader("Top 10 important features")
st.bar_chart(importance, horizontal=True)
st.caption("How much the F1 score drops when a column is shuffled. "
           "This shows what the model relies on, not what causes churn.")
