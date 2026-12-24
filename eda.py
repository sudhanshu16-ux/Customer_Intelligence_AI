import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/customers.csv")

print(df.head())
print(df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nColumn Names:")
print(df.columns.tolist())
# Basic statistical analysis

print("\nCustomer Data Summary")

print(df.describe())

# Average customer age
print("\nAverage Age:")
print(df["Age"].mean())

# Average annual income
print("\nAverage Annual Income:")
print(df["AnnualIncome"].mean())

# Average spending
print("\nAverage Customer Spending:")
print(df["TotalSpend"].mean())

# Customer churn count
print("\nCustomer Churn Count:")
print(df["Churn"].value_counts())
# Customer age distribution
plt.figure(figsize=(8, 5))

plt.hist(df["Age"], bins=15, edgecolor="black")

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# Customer spending distribution
plt.figure(figsize=(8, 5))

plt.hist(df["TotalSpend"], bins=15, edgecolor="black")

plt.title("Customer Spending Distribution")
plt.xlabel("Total Spend")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# Customer churn distribution
churn_counts = df["Churn"].value_counts().sort_index()

plt.figure(figsize=(7, 5))

plt.bar(
    ["Not Churned", "Churned"],
    churn_counts.values,
    edgecolor="black"
)

plt.title("Customer Churn Analysis")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()