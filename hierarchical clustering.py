import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# 1. Load and scale the dataset
X = load_iris().data
X_scaled = StandardScaler().fit_transform(X)

# 2. Plot the dendrogram to inspect cluster splits
linked = linkage(X_scaled, method='ward')
plt.figure(figsize=(10, 5))
dendrogram(linked, truncate_mode='lastp', p=12)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Cluster Size")
plt.ylabel("Euclidean Distance")
plt.show()

# 3. Fit the model and get cluster labels
model = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
labels = model.fit_predict(X_scaled)

print("Cluster labels:", labels)
