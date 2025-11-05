# pip install pandas numpy scikit-learn matplotlib seaborn

# -----------------------------------------------------
# K-Means Clustering - Python Code (With Saving)
# -----------------------------------------------------

# Step 1️⃣: Import Libraries
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2️⃣: Load your cleaned dataset
file_path = "./data/cleaned_dataset.csv"  # Replace with your dataset filename
data = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Shape of data:", data.shape)
print("\nFirst few rows:\n", data.head())

# Step 3️⃣: Select only numeric columns
numeric_data = data.select_dtypes(include=[np.number])
if numeric_data.empty:
    raise ValueError("No numeric columns found for clustering. Please check your dataset.")

# Step 4️⃣: Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_data)

# Step 5️⃣: Take number of clusters (K) from user
K = int(input("Enter the number of clusters (K): "))

# Step 6️⃣: Apply K-Means clustering
kmeans = KMeans(n_clusters=K, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

# Step 7️⃣: Add cluster labels to the dataset
data["Cluster"] = clusters
print("\n✅ Cluster labels assigned successfully!")
print(data["Cluster"].value_counts())

# Step 8️⃣: Visualize clusters (using first two numeric columns)
if numeric_data.shape[1] >= 2:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=numeric_data.columns[0],
        y=numeric_data.columns[1],
        hue=data["Cluster"],
        palette="tab10",
        data=data,
        s=80,
        edgecolor="black"
    )
    plt.title("K-Means Clustering Results")
    plt.xlabel(numeric_data.columns[0])
    plt.ylabel(numeric_data.columns[1])
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough numeric columns for visualization.")

# Step 9️⃣: Save clustered dataset to CSV
output_file = "kmeans_clustered_data.csv"
data.to_csv(output_file, index=False)
print(f"\n💾 Clustered data saved as '{output_file}'")
