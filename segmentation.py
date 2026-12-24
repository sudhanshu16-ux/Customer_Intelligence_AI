import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load customer data
df = pd.read_csv("data/customers.csv")

# Select features for customer segmentation
features = [
    "AnnualIncome",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpend"
]

X = df[features]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Segment"] = kmeans.fit_predict(X_scaled)

# Check number of customers in each segment
print("\nCustomer Segments:")
print(df["Segment"].value_counts().sort_index())

# Analyse each segment
print("\nSegment Analysis:")
print(df.groupby("Segment")[features].mean().round(2))

# Save segmented customer data
df.to_csv("data/customer_segments.csv", index=False)

print("\nCustomer segmentation completed!")
print("File saved: data/customer_segments.csv")

# Visualize customer segments
plt.figure(figsize=(9, 6))

plt.scatter(
    df["AnnualIncome"],
    df["SpendingScore"],
    c=df["Segment"],
    cmap="viridis",
    alpha=0.7
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.colorbar(label="Customer Segment")

plt.tight_layout()
plt.show()
plt.close()

# Check how the number of clusters affects inertia

inertia_values = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia_values.append(model.inertia_)


# Plot the elbow graph

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.xticks(range(1, 11))

plt.tight_layout()
plt.show()
plt.close()
