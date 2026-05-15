import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# Show first rows
print(df.head())

# Select columns for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42)

# Create Cluster Column
df['Cluster'] = kmeans.fit_predict(X)

# Create Customer Types
def customer_type(cluster):
    types = {
        0: "Premium Customers",
        1: "Budget Customers",
        2: "Young Trend Buyers",
        3: "Smart Shoppers",
        4: "Luxury Buyers"
    }
    return types.get(cluster)

df['Customer Type'] = df['Cluster'].apply(customer_type)

# Show updated data
print(df.head())

# Export final dataset
df.to_csv("customer_segments.csv", index=False)

# Visualization
plt.figure(figsize=(10,7))

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=df['Cluster']
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("AI Customer Segmentation")

plt.show()

print("Customer segmentation completed successfully!")