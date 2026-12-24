"""Train and evaluate the customer churn model.

The dataset is synthetic, so evaluation scores are for demonstration only.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpend",
    "LastPurchaseDaysAgo",
]

df = pd.read_csv("data/customers.csv")
X = df[FEATURES]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Balanced class weights help the model pay more attention to the
# minority churn class instead of favouring the majority class.
evaluation_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )),
])
evaluation_model.fit(X_train, y_train)

y_pred = evaluation_model.predict(X_test)
y_probability = evaluation_model.predict_proba(X_test)[:, 1]

print("Holdout accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Holdout ROC-AUC:", round(roc_auc_score(y_test, y_probability), 3))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
print("\nClassification report:")
print(classification_report(
    y_test, y_pred, labels=[0, 1],
    target_names=["Not Churned", "Churned"],
    zero_division=0,
))

# Refit on all available rows for the interactive prediction page.
production_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )),
])
production_model.fit(X, y)

Path("models").mkdir(exist_ok=True)
joblib.dump(production_model, "models/churn_model.pkl")
print("\nProduction model trained on all 500 rows and saved.")
print("Note: synthetic data cannot establish real-world predictive performance.")
