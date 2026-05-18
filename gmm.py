import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs

# 1. Generate synthetic data with significant overlap
# We use a higher cluster_std (1.8) to force the clusters to mix
X, y = make_blobs(n_samples=400, centers=2, cluster_std=1.8, random_state=42)

# 2. Initialize and Fit Gaussian Mixture Model
# n_components=2 because we have two groups of data
gmm = GaussianMixture(n_components=2, random_state=42)
gmm.fit(X)

# 3. Predict Soft Probabilities
labels = gmm.predict(X)
probs = gmm.predict_proba(X)

# 4. Calculate 'Certainty' for visualization
# We take the maximum probability for each point (how sure it is of its chosen cluster)
certainty = probs.max(axis=1)

# 5. Advanced Visualization
plt.figure(figsize=(10, 7))

# We map 'alpha' and 's' (size) to the certainty variable
# Highly certain points = Large and Solid
# Uncertain (overlapping) points = Small and Transparent
scatter = plt.scatter(X[:, 0], X[:, 1], 
                      c=labels, 
                      s=certainty * 100, 
                      alpha=certainty, 
                      cmap='viridis', 
                      edgecolors='black', 
                      linewidths=0.5)

plt.title("GMM: Visualizing Probability & Overlap\n(Faded/Small points = Model is unsure)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(scatter, label="Cluster Assignment (Color)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# 6. Detailed Analysis of the "Soft" Clustering
print("--- GMM Probabilistic Analysis ---")
print(f"Total points analyzed: {len(X)}")

# Find points where the model is confused (e.g., less than 65% sure)
confused_mask = certainty < 0.65
confused_points = X[confused_mask]

print(f"Points in the 'Uncertain Zone' (Prob < 0.65): {len(confused_points)}")

if len(confused_points) > 0:
    print("\nSample Probabilities for Uncertain Points:")
    # Show [Prob of Cluster 0, Prob of Cluster 1]
    print(probs[confused_mask][:5].round(3))