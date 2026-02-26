# 🏠 Min-Max Normalization & PCA Workshop

**Team Name:** Group 5  
**Team Members:** Preeja Anilal (8791796), MINH THUAN (8730956), Anthony Nosa Izevbokun (9016626)

## 📘 Workshop Overview

This workshop introduces two foundational techniques in Machine Learning preprocessing and dimensionality reduction:

- **Min-Max Normalization**
- **Principal Component Analysis (PCA)**

Using a real-world **housing dataset** (`data/housing_data.csv`), we explore why raw feature scales harm ML models, implement Min-Max normalization from scratch on all relevant numerical features, then extend the analysis with PCA to identify the most important structure in the data and relate principal components to the target variable (**Price**).

Designed for active learning, collaborative coding, and reflective thinking.

---

## 🧠 Topics Covered

### 1️⃣ Min-Max Normalization
- Why raw scales cause problems (KNN, linear regression, neural networks)
- Linear feature scaling: \( x_{\text{normalized}} = \frac{x - x_{\text{min}}}{x_{\text{max}} - x_{\text{min}}} \)
- Implementation from scratch (no sklearn for normalization)
- Handling edge cases (e.g., constant columns)
- Why normalization matters for ML algorithms

### 2️⃣ Principal Component Analysis (PCA)
- Variance maximization and orthogonal principal components
- Eigenvectors and eigenvalues (conceptual level)
- Dimensionality reduction and cumulative explained variance
- Feature loadings and interpreting PC1/PC2
- Relating principal components to the target (`Price`)

---

## 🎯 What the Notebook Does

1. **Load housing data** — `House_ID`, `Price`, `Area_sqft`, `Num_Bedrooms`, `Num_Bathrooms`, `Year_Built`, `Lot_Size`.
2. **Implement Min-Max normalization** on `Price`, `Area_sqft`, `Num_Bedrooms`, `Num_Bathrooms`, `Lot_Size` (new columns with `_norm` suffix).
3. **Talking Points #1** — Why normalization matters for distance-based and gradient-based models.
4. **PCA on normalized features** — Build feature matrix from `_norm` columns, fit PCA, compute variance explained, loadings, and correlation of each PC with `Price`.
5. **Deliverables** — How many PCs explain ≥ 90% variance; which features contribute most to PC1/PC2; which PC is most correlated with `Price`; interpretation of PC1.
6. **Talking Points #2** — Insights from PCA (variance, feature groupings, relationship to `Price`).

---

## 📂 Repository Contents

| Item | Description |
|------|-------------|
| `MinMax_Normalization_Workshop.ipynb` | Main workshop notebook (Min-Max + PCA) |
| `data/housing_data.csv` | Housing dataset |
| `requirements.txt` | Python dependencies (pandas, numpy, scikit-learn, jupyter, etc.) |
| `README.md` | This file |

---

## 🚀 Setup & Run

1. **Clone the repo** (or navigate to this folder).

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter and open the notebook:**
   ```bash
   jupyter notebook MinMax_Normalization_Workshop.ipynb
   ```
   Or open `MinMax_Normalization_Workshop.ipynb` in VS Code / Cursor.

---

## 🎯 Expected Learning Outcomes

By the end of this workshop, you should be able to:

- Implement Min-Max normalization across numerical features of a dataset.
- Explain why feature scaling is necessary before PCA.
- Apply PCA to a normalized housing dataset and interpret variance explained.
- Determine how many principal components explain ≥ 90% of the variance.
- Interpret feature loadings and relate principal components to a target variable.
- Document “talking points” on implementation and interpretation.

---

## 📌 Why This Matters

Feature scaling and dimensionality reduction are critical in modern ML workflows. Understanding both the mechanics and interpretation of these techniques prepares you for model optimization, feature engineering, data preprocessing pipelines, and real-world deployment.
