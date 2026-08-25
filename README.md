# 🧬 Protein Tertiary Structure — RMSD Prediction

A Machine Learning & Deep Learning capstone project that predicts the **RMSD (Root Mean Square Deviation)** of a candidate protein's 3D structure from its physicochemical features — without needing the experimentally verified native structure.

> Built as part of the NAVTTC Prime Minister's Hunarmand Pakistan Program — Artificial Intelligence Course, Assignment 7 (Capstone Mini-Project).

🔗 **Live Demo:** [Streamlit App](#) *(add your Streamlit Cloud link here)*

---

## 📌 Problem Statement

Determining how accurate a computationally predicted protein structure is requires comparing it to the true (native) structure — which is often expensive or unavailable. This project predicts that accuracy score (RMSD) directly from nine physicochemical features, helping researchers rapidly triage candidate structures in drug discovery and disease research (similar in spirit to structure-quality assessment used alongside tools like AlphaFold).

**Formal statement:** Given 9 physicochemical features (F1–F9) describing a protein's predicted tertiary structure, predict its RMSD (a continuous value) relative to the native structure.

## 📊 Dataset

- **Source:** CASP (Critical Assessment of Structure Prediction) — Physicochemical Properties of Protein Tertiary Structure dataset
- **Size:** 45,730 samples, 9 numerical features + 1 continuous target (RMSD)
- **Why this dataset:** Derived from a globally recognized structural bioinformatics benchmark, clean and fully numerical, and large enough to meaningfully train both classical ML and deep learning models.

## 🛠️ Approach

1. **EDA** — distribution analysis, correlation heatmap, outlier detection
2. **Preprocessing** — feature scaling, leakage-free train/validation/test split
3. **Classical ML** — Linear Regression, Random Forest, XGBoost (+ GridSearchCV tuning, cross-validation)
4. **Deep Learning** — Feedforward Neural Network (Keras) with Dropout + Early Stopping
5. **Evaluation** — RMSE, MAE, R² across all models, best model selected automatically by lowest validation RMSE
6. **Explainability** — SHAP values + feature importance
7. **Deployment** — Streamlit web app for live predictions

## 📈 Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Random Forest** ⭐ | **3.615** | **2.504** | **0.645** |
| Random Forest (Tuned) | 3.615 | 2.507 | 0.645 |
| XGBoost (Tuned) | 3.625 | 2.543 | 0.643 |
| XGBoost | 3.870 | 2.846 | 0.593 |
| Deep Learning (MLP) | 4.025 | 2.937 | 0.560 |
| Linear Regression | 5.206 | 4.357 | 0.264 |

**Best Model:** Random Forest — **Test Set Performance:** RMSE 3.6515 | MAE 2.5227 | R² 0.6488

Random Forest was selected as it achieved the lowest validation RMSE among all models, and its performance held consistent on the held-out test set, indicating good generalization without overfitting.

## 🗂️ Project Structure

```
├── notebooks/
│   └── Assignment7_LaraibNadeem.ipynb   # Full pipeline: EDA → Preprocessing → ML → DL → Evaluation → SHAP
├── app/
│   ├── app.py                           # Streamlit web application
│   ├── best_model.pkl                   # Trained Random Forest model
│   └── scaler.pkl                       # Fitted StandardScaler
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

```bash
git clone <your-repo-url>
cd <repo-name>
pip install -r requirements.txt
streamlit run app/app.py
```

## 🧰 Tools & Technologies

Python · Pandas · NumPy · Scikit-learn · XGBoost · TensorFlow/Keras · SHAP · Matplotlib · Seaborn · Streamlit · Joblib

## 👤 Author

**Laraib Nadeem**
NAVTTC — Artificial Intelligence (Machine Learning & Deep Learning)
