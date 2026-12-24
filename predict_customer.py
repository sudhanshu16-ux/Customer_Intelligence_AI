import pandas as pd
import joblib

# Load trained churn prediction model
model = joblib.load("models/churn_model.pkl")

print("Customer Churn Prediction System")
print("--------------------------------")

# Get customer information

age = int(input("Enter customer age: "))

annual_income = float(input("Enter annual income: "))

spending_score = float(input("Enter spending score (0-100): "))

purchase_frequency = int(input("Enter purchase frequency: "))

total_spend = float(input("Enter total spend: "))

last_purchase_days = int(input("Days since last purchase: "))

# Prepare the input for the model

customer_data = pd.DataFrame([{
    "Age": age,
    "AnnualIncome": annual_income,
    "SpendingScore": spending_score,
    "PurchaseFrequency": purchase_frequency,
    "TotalSpend": total_spend,
    "LastPurchaseDaysAgo": last_purchase_days
}])


# Predict churn and calculate its probability

prediction = model.predict(customer_data)
churn_probability = model.predict_proba(customer_data)[0][1]

print("\nChurn Probability:")
print(round(churn_probability * 100, 2), "%")
# Display prediction result

print("\nCustomer Prediction Result:")

if prediction[0] == 1:
    print("High Risk: Customer may churn.")
else:
    print("Low Risk: Customer may not churn.")
