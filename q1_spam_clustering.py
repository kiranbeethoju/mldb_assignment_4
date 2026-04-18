import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Load the spambase dataset
print("Loading the spambase dataset...")
data = pd.read_csv('Assignment 4- datasets/Q1- UCI Spam clustering/spambase.data', header=None)

# Last column is the target (spam or not spam)
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

print(f"Dataset shape: {X.shape}")
print(f"Number of spam emails: {np.sum(y)}")
print(f"Number of non-spam emails: {len(y) - np.sum(y)}")

# Part 1: PCA for visualization
print("\n" + "="*50)
print("Performing PCA for visualization...")
print("="*50)

# First, standardize the data since PCA is sensitive to scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA with 3 components for 3D visualization
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

print(f"Explained variance ratio (3 components): {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.4f}")

# Visualize the data in 2D using first two components
plt.figure(figsize=(10, 6))
plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c='blue', alpha=0.5, label='Non-Spam')
plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c='red', alpha=0.5, label='Spam')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Spam Data Visualization using PCA (2 Components)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('q1_pca_2d.png', dpi=150, bbox_inches='tight')
print("Saved 2D PCA plot to q1_pca_2d.png")

# 3D visualization
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], X_pca[y == 0, 2], c='blue', alpha=0.5, label='Non-Spam')
ax.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], X_pca[y == 1, 2], c='red', alpha=0.5, label='Spam')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
ax.set_title('Spam Data Visualization using PCA (3 Components)')
ax.legend()
plt.savefig('q1_pca_3d.png', dpi=150, bbox_inches='tight')
print("Saved 3D PCA plot to q1_pca_3d.png")

# Part 2: K-Means Clustering on Original Features
print("\n" + "="*50)
print("K-Means Clustering on Original Features")
print("="*50)

kmeans_original = KMeans(n_clusters=2, random_state=42, n_init=10)
cluster_labels_original = kmeans_original.fit_predict(X_scaled)

# Calculate metrics
sse_original = kmeans_original.inertia_
silhouette_original = silhouette_score(X_scaled, cluster_labels_original)

print(f"SSE (Sum of Squared Errors): {sse_original:.4f}")
print(f"Silhouette Score: {silhouette_original:.4f}")

# Confusion matrix - need to handle possible label flipping
# K-means might assign 0 to spam and 1 to non-spam, or vice versa
# We'll check both possibilities
cm1 = confusion_matrix(y, cluster_labels_original)
cm2 = confusion_matrix(y, 1 - cluster_labels_original)

# Choose the confusion matrix that gives better diagonal sum
if np.trace(cm1) > np.trace(cm2):
    cm = cm1
    labels = cluster_labels_original
else:
    cm = cm2
    labels = 1 - cluster_labels_original

print("\nConfusion Matrix:")
print(cm)
print("  Predicted 0   Predicted 1")
print(f"Actual 0:    {cm[0,0]:>6}        {cm[0,1]:>6}")
print(f"Actual 1:    {cm[1,0]:>6}        {cm[1,1]:>6}")

# Calculate classification metrics
accuracy = accuracy_score(y, labels)
precision = precision_score(y, labels)
recall = recall_score(y, labels)
f1 = f1_score(y, labels)

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Part 3: K-Means Clustering on PCA-reduced Features
print("\n" + "="*50)
print("K-Means Clustering on PCA-reduced Features")
print("="*50)

kmeans_pca = KMeans(n_clusters=2, random_state=42, n_init=10)
cluster_labels_pca = kmeans_pca.fit_predict(X_pca)

sse_pca = kmeans_pca.inertia_
silhouette_pca = silhouette_score(X_pca, cluster_labels_pca)

print(f"SSE (Sum of Squared Errors): {sse_pca:.4f}")
print(f"Silhouette Score: {silhouette_pca:.4f}")

# Handle label flipping for PCA clustering
cm1_pca = confusion_matrix(y, cluster_labels_pca)
cm2_pca = confusion_matrix(y, 1 - cluster_labels_pca)

if np.trace(cm1_pca) > np.trace(cm2_pca):
    cm_pca = cm1_pca
    labels_pca = cluster_labels_pca
else:
    cm_pca = cm2_pca
    labels_pca = 1 - cluster_labels_pca

print("\nConfusion Matrix:")
print(cm_pca)
print("  Predicted 0   Predicted 1")
print(f"Actual 0:    {cm_pca[0,0]:>6}        {cm_pca[0,1]:>6}")
print(f"Actual 1:    {cm_pca[1,0]:>6}        {cm_pca[1,1]:>6}")

accuracy_pca = accuracy_score(y, labels_pca)
precision_pca = precision_score(y, labels_pca)
recall_pca = recall_score(y, labels_pca)
f1_pca = f1_score(y, labels_pca)

print(f"\nAccuracy:  {accuracy_pca:.4f}")
print(f"Precision: {precision_pca:.4f}")
print(f"Recall:    {recall_pca:.4f}")
print(f"F1-Score:  {f1_pca:.4f}")

# Part 4: Comparison
print("\n" + "="*50)
print("COMPARISON: Original Features vs PCA Features")
print("="*50)
print(f"{'Metric':<20} {'Original':<15} {'PCA':<15}")
print("-" * 50)
print(f"{'SSE':<20} {sse_original:<15.4f} {sse_pca:<15.4f}")
print(f"{'Silhouette Score':<20} {silhouette_original:<15.4f} {silhouette_pca:<15.4f}")
print(f"{'Accuracy':<20} {accuracy:<15.4f} {accuracy_pca:<15.4f}")
print(f"{'Precision':<20} {precision:<15.4f} {precision_pca:<15.4f}")
print(f"{'Recall':<20} {recall:<15.4f} {recall_pca:<15.4f}")
print(f"{'F1-Score':<20} {f1:<15.4f} {f1_pca:<15.4f}")

# Part 5: Discussion of K-Means limitations
print("\n" + "="*50)
print("LIMITATIONS OF K-MEANS CLUSTERING")
print("="*50)
print("""
1. Assumes spherical clusters: K-Means assumes clusters are spherical and
   equally sized, which may not be true for real-world data like emails.

2. Requires specifying K: We need to know the number of clusters beforehand.
   Here we used K=2 because we know there are spam and non-spam, but in
   unsupervised scenarios, determining K is challenging.

3. Sensitive to initialization: Different initializations can lead to
   different results (we used n_init=10 to mitigate this).

4. Sensitive to outliers: Outliers can significantly affect the cluster
   centroids and thus the clustering results.

5. Works poorly with non-linear boundaries: If the clusters have complex
   non-linear boundaries, K-Means may not perform well.

6. All features treated equally: K-Means doesn't account for feature
   importance, which is why we used standardization.

7. Hard clustering: Each point is assigned to exactly one cluster, which
   may not be realistic (some emails could be borderline spam).

In this spam dataset, we can see that while the clustering performs
reasonably well, the accuracy is not perfect, which could be due to
the overlapping nature of spam and non-spam features in the feature space.
""")

# Visualize the clustered data
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Original features (using PCA just for visualization)
axes[0].scatter(X_pca[labels == 0, 0], X_pca[labels == 0, 1], c='blue', alpha=0.5, label='Cluster 0')
axes[0].scatter(X_pca[labels == 1, 0], X_pca[labels == 1, 1], c='red', alpha=0.5, label='Cluster 1')
axes[0].set_xlabel('Principal Component 1')
axes[0].set_ylabel('Principal Component 2')
axes[0].set_title('K-Means Clustering on Original Features\n(visualized using PCA)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# PCA features clustering
axes[1].scatter(X_pca[labels_pca == 0, 0], X_pca[labels_pca == 0, 1], c='blue', alpha=0.5, label='Cluster 0')
axes[1].scatter(X_pca[labels_pca == 1, 0], X_pca[labels_pca == 1, 1], c='red', alpha=0.5, label='Cluster 1')
axes[1].set_xlabel('Principal Component 1')
axes[1].set_ylabel('Principal Component 2')
axes[1].set_title('K-Means Clustering on PCA Features')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('q1_clustering_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved clustering comparison plot to q1_clustering_comparison.png")

print("\nAnalysis complete!")
