import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# 1. Generate sample data
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)

# 2. Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Initialize and fit the K-Means model
kmeans = KMeans(n_clusters=4, init="k-means++", random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# 4. Access results
centroids = kmeans.cluster_centers_
print(f"Inertia (WCSS): {kmeans.inertia_:.2f}")

# 5. Visualize the clusters
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap="viridis", s=50)
plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200, label="Centroids")
plt.title("K-Means Clustering")
plt.legend()
plt.show()
