import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible random data
np.random.seed(42)

# Number of customers
n = 500

# Generate customer information
data = {
    "CustomerID": range(1001, 1001 + n),

    "Age": np.random.randint(18, 65, n),

    "Gender": np.random.choice(
        ["Male", "Female"], n
    ),

    "AnnualIncome": np.random.randint(
        20000, 150000, n
    ),

    "SpendingScore": np.random.randint(
        1, 101, n
    ),

    "PurchaseFrequency": np.random.randint(
        1, 30, n
    ),

    "TotalSpend": np.random.randint(
        500, 50000, n
    ),

    "LastPurchaseDaysAgo": np.random.randint(
        1, 180, n
    )
}

# Create DataFrame
df = pd.DataFrame(data)

# Generate demo churn labels
churn_probability = (
    0.10
    + 0.003 * df["LastPurchaseDaysAgo"]
    - 0.008 * df["PurchaseFrequency"]
)

churn_probability = np.clip(
    churn_probability, 0.05, 0.90
)

df["Churn"] = (
    np.random.random(n) < churn_probability
).astype(int)

# Create data folder if missing
data_folder = Path("data")
data_folder.mkdir(exist_ok=True)

# Save dataset
file_path = data_folder / "customers.csv"
df.to_csv(file_path, index=False)

print("Customer dataset created successfully!")
print("Total customers:", len(df))
print("\nFirst 5 customers:")
print(df.head())

print("\nDataset saved at:", file_path)