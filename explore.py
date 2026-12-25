import pandas as pd

df = pd.read_csv("data/churn.csv")
df["Churned"] = (df["Churn"] == "Yes").astype(int)

print("Overall churn rate:", round(df["Churned"].mean() * 100, 1), "%")

for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
    print("\n", (df.groupby(col)["Churned"].mean() * 100).round(1))

print("\n", df.groupby("Churn")[["tenure", "MonthlyCharges"]].mean().round(1))