import streamlit as st
import numpy as np
import joblib

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Protein RMSD Predictor",
    page_icon="🧬",
    layout="centered",
)

# ---------------------------------------------------------
# Load model & scaler (cached so it only loads once)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Make sure `best_model.pkl` and `scaler.pkl` "
        "are in the same folder as this app."
    )
    st.stop()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🧬 Protein Tertiary Structure — RMSD Predictor")
st.markdown(
    """
Predict the **RMSD (Root Mean Square Deviation)** of a candidate protein
structure from its physicochemical features — without needing the
experimentally verified native structure.

Built as part of the NAVTTC AI Capstone Project (CASP dataset).
"""
)
st.divider()

# ---------------------------------------------------------
# Feature input ranges (from dataset describe(), used as sensible slider bounds)
# ---------------------------------------------------------
FEATURES = {
    "F1": {"label": "F1 — Total surface area",              "min": 2392.0,   "max": 40034.9,  "default": 8898.8},
    "F2": {"label": "F2 — Non-polar exposed area",           "min": 403.5,    "max": 15312.0,  "default": 2668.2},
    "F3": {"label": "F3 — Fractional area of exposed area",  "min": 0.0925,   "max": 0.5777,   "default": 0.3002},
    "F4": {"label": "F4 — Fractional area of exposed non-polar residue", "min": 10.31, "max": 369.32, "default": 87.74},
    "F5": {"label": "F5 — Euclidean distance",                "min": 319490.2, "max": 5472011.0, "default": 1237219.0},
    "F6": {"label": "F6 — Secondary structure penalty",       "min": 31.97,    "max": 598.41,   "default": 126.18},
    "F7": {"label": "F7 — Spatial distribution constraints (N)", "min": 0.0,   "max": 105948.2, "default": 3840.17},
    "F8": {"label": "F8 — Spatial distribution constraints (C)", "min": 0.0,   "max": 350.0,    "default": 54.0},
    "F9": {"label": "F9 — Relative accessible surface area",  "min": 15.23,    "max": 55.30,    "default": 35.30},
}

st.subheader("Enter Physicochemical Feature Values")
st.caption("Sliders default to the dataset's median value — adjust to match your candidate structure.")

col1, col2 = st.columns(2)
inputs = {}
feature_keys = list(FEATURES.keys())

for i, key in enumerate(feature_keys):
    meta = FEATURES[key]
    target_col = col1 if i % 2 == 0 else col2
    with target_col:
        inputs[key] = st.number_input(
            meta["label"],
            min_value=float(meta["min"]),
            max_value=float(meta["max"]),
            value=float(meta["default"]),
            format="%.4f",
        )

st.divider()

# ---------------------------------------------------------
# Predict
# ---------------------------------------------------------
if st.button("🔍 Predict RMSD", type="primary", use_container_width=True):
    X = np.array([[inputs[k] for k in feature_keys]])

    model_name = type(model).__name__
    # Linear Regression / Deep learning wrappers were trained on scaled features;
    # tree-based models (Random Forest / XGBoost) were trained on raw features.
    if model_name in ("LinearRegression",) or "keras" in model_name.lower() or "sequential" in model_name.lower():
        X_input = scaler.transform(X)
    else:
        X_input = X

    prediction = float(np.ravel(model.predict(X_input))[0])
    prediction = max(0.0, prediction)  # RMSD can't be negative

    st.success(f"### Predicted RMSD: `{prediction:.3f}`")

    if prediction < 5:
        st.info("✅ Low RMSD — structure is close to the native (true) fold. High-confidence prediction.")
    elif prediction < 12:
        st.warning("⚠️ Moderate RMSD — structure shows noticeable deviation from the native fold.")
    else:
        st.error("❌ High RMSD — structure deviates significantly from the native fold.")

st.divider()
st.caption(
    "Model: Random Forest Regressor · Trained on the CASP Protein Tertiary Structure dataset · "
    "NAVTTC AI Capstone Project"
)