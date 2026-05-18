<div align="center">

# <span style="color:#10b981">Probabilistic Soft Partitioning (Gaussian Mixture Models)</span>

![Python](https://img.shields.io/badge/Python-3.10%2B-1e293b?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Computation-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-10b981?style=for-the-badge)

<br/>

<h3>
  <em>"Quantifying Overlap and Spatial Membership Certainty through Expectation-Maximization Distributions"</em><br/>
</h3>

<br/>

[📌 Overview](#-overview) • [✨ Features](#-features) • [🚀 Pipeline Flow](#-pipeline-flow) • [⚙️ Installation](#%EF%B8%8F-installation) • [📊 Data Profiles](#-synthetic-blob-data-profiles) • [🧠 Mathematical Foundations](#-mathematical-foundations) • [🤝 Contributing](#-contributing)

</div>

---

## 📌 Overview

**Probabilistic Soft Partitioning** is an advanced unsupervised learning repository that implements **Gaussian Mixture Models (GMM)** to resolve structural data boundaries where clusters heavily overlap. Unlike hard-clustering models (such as K-Means) that assign points to rigid groups, this project evaluates continuous density distributions to assign membership probabilities.

The pipeline simulates mixed synthetic blobs, applies the Expectation-Maximization ($EM$) framework, isolates low-confidence data points in the "Uncertain Zone", and builds a scatter dashboard where marker size and transparency dynamically show model certainty.

---

## ✨ Features

### 🎯 Core Capabilities
| Feature | Description |
|---|---|
| 🧪 **Overlapping Synthetic Synthesis**| Generates mixed clusters using `make_blobs` with standard deviations forced out to $1.8$. |
| 🎲 **Soft Probability Evaluation** | Computes multi-component probability matrices via `predict_proba` instead of discrete index values. |
| 🎯 **Certainty Mapping Matrix** | Extracts maximum probability values per vector row to calculate model tracking confidence. |
| ⚠️ **Uncertain Zone Analysis** | Flags data indices where certainty drops below $65\%$, isolating boundary points. |
| 🎨 **Certainty Scatter Dashboard**| Renders an advanced Matplotlib canvas mapping dot sizing and transparency to certainty scores. |

### 🌟 Design Highlights
- 🧠 **Density-Driven Geometry** — Utilizes Gaussian bell curves to adapt to different cluster shapes, volumes, and densities.
- 📉 **Confidence Visualization** — Uses faint, small markers for highly confused boundary items and solid, bold markers for stable points.
- ⚙️ **Probabilistic Array Tracking** — Formats uncertainty metrics into rounded multidimensional arrays for clear terminal reporting.

---

## 🚀 Pipeline Flow

┌─────────────────────────────────────────────────────────┐│               HIGHLY OVERLAPPING DATA INGESTION         ││          (400 Mixed Sample Nodes | Cluster Std = 1.8)   │└─────────────────────────────────────────────────────────┘│▼[ Multi-Component GMM Model Initialization ]│▼┌───────────────────────────────────────────────────────┐│            EXPECTATION-MAXIMIZATION RUN               ││    Iterate Log-Likelihood Estimates to Fit Gaussians   │└───────────────────────────┬───────────────────────────┘│▼[ Predict Component Probabilities ]│▼┌───────────────────────────────────────────────────────┐│               CERTAINTY MATRIX ANALYSIS               ││  Extract Max Probs & Segregate Confused Zone (<0.65)   │└───────────────────────────┬───────────────────────────┘│▼┌─────────────────────────────────────────────────────────┐│               PROBABILISTIC CLUSTER MAP                 ││                                                         ││   Render: Dynamic Alpha & Size Scaled Scatter Canvas    ││   Metric: Faded/Small Points = High Cluster Mix         ││   Output: Terminal Distribution Arrays Summary          │└─────────────────────────────────────────────────────────┘
---

## ⚙️ Installation

### Prerequisites

Ensure you have the following packages active on your system:
- Python 3.10+
- Git

---

### 🔧 Step-by-Step Setup

**1. Clone the Repository**
```bash
git clone [https://github.com/jaweriashakoor/Probabilistic-GMM-Soft-Clustering.git](https://github.com/jaweriashakoor/Probabilistic-GMM-Soft-Clustering.git)
cd Probabilistic-GMM-Soft-Clustering
2. Create a Virtual EnvironmentBashpython -m venv myenv

# Windows (PowerShell)
.\myenv\Scripts\Activate.ps1

# Linux / macOS
source myenv/bin/activate
3. Install DependenciesBashpip install numpy scikit-learn matplotlib
4. Run the Probabilistic Clustering EngineBashpython gmm_clustering.py
📊 Synthetic Blob Data ProfilesThe generation script sets up a challenging mathematical structure by intentionally mixing spatial distributions:Component TargetCentral Anchor CoordinateLocal Variational Spread (cluster_std)Assigned Classification Color MapGaussian Component 0Dynamically Generated1.8 (High Overlap Spread)Low Value Core (viridis)Gaussian Component 1Dynamically Generated1.8 (High Overlap Spread)High Value Core (viridis)🧠 Mathematical FoundationsSoft Membership Probabilities vs Hard AssignmentsUnlike K-Means, which assigns a point entirely to one cluster center, a Gaussian Mixture Model models the data as a combination of multiple normal distributions. The probability that a data point $x$ belongs to a specific cluster component $k$ is calculated using Bayes' theorem:$$\gamma(z_{ik}) = P(z_{ik} = 1 \mid x_i) = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$Where:$\pi_k$ represents the mixture weight (prior probability) of component $k$.$\mathcal{N}(x_i \mid \mu_k, \Sigma_k)$ is the Gaussian probability density function for that component with mean $\mu_k$ and covariance matrix $\Sigma_k$.Expectation-Maximization ($EM$) Core LoopThe model parameters are optimized iteratively using the Expectation-Maximization ($EM$) Algorithm:Expectation Step (E-Step): Computes the responsibilities $\gamma(z_{ik})$—the probability that each component generated each data point—using current parameter estimates.Maximization Step (M-Step): Re-estimates the weights $\pi_k$, means $\mu_k$, and covariances $\Sigma_k$ to maximize the data's overall log-likelihood.Points landing in the middle of overlapping boundaries receive split probabilities (e.g., [0.51, 0.49]), automatically triggering the transparent, small markers on your visual dashboard.🤝 ContributingContributions make the open-source community an incredible space to build, learn, and grow!Bash# 1. Fork the Repository
# 2. Setup a new feature branch
git checkout -b feature/aic-bic-optimization

# 3. Commit code additions
git commit -m "Add: BIC/AIC criterion graph computation loops"

# 4. Push updates to origin
git push origin feature/aic-bic-optimization

# 5. Open a Pull Request
📄 LicenseThis repository is distributed as open-source software under the terms of the MIT License.
