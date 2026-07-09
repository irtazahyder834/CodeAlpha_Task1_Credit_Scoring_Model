"""
app.py
======
Streamlit web application for the Disease Prediction (Heart Disease) project.

Run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

MODELS_DIR = "models"
DATASET_PATH = os.path.join("dataset", "heart.csv")
SCREENSHOTS_DIR = "screenshots"

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

st.set_page_config(
    page_title="Disease Prediction | Heart Disease Risk",
    page_icon="🫀",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Custom styling
# ----------------------------------------------------------------------------
st.markdown("""
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #d63447;
        margin-bottom: 0;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555;
        margin-top: 0;
    }
    .result-card {
        padding: 1.4rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.1rem;
    }
    .risk-high { background-color: #ffe1e1; border: 2px solid #d63447; }
    .risk-moderate { background-color: #fff4cc; border: 2px solid #e0a800; }
    .risk-low { background-color: #e1ffe6; border: 2px solid #2e8b57; }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_name.txt")) as f:
        model_name = f.read().strip()
    return model, scaler, feature_columns, model_name


@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


def risk_level(probability: float):
    if probability < 0.35:
        return "Low Risk", "risk-low", "🟢"
    elif probability < 0.65:
        return "Moderate Risk", "risk-moderate", "🟡"
    else:
        return "High Risk", "risk-high", "🔴"


def main():
    st.markdown('<p class="main-title">🫀 Disease Prediction from Medical Data</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">AI-powered heart disease risk assessment tool — CodeAlpha ML Internship</p>', unsafe_allow_html=True)
    st.divider()

    model, scaler, feature_columns, model_name = load_artifacts()

    tab1, tab2, tab3 = st.tabs(["🩺 Predict", "📊 Model Insights", "📁 Dataset Overview"])

    # ------------------------------------------------------------------
    # TAB 1: Prediction
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Enter Patient Details")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=50)
            sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
            cp = st.selectbox(
                "Chest Pain Type",
                options=[
                    ("Typical Angina", 0), ("Atypical Angina", 1),
                    ("Non-Anginal Pain", 2), ("Asymptomatic", 3)
                ], format_func=lambda x: x[0])[1]
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120)
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)

        with col2:
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            restecg = st.selectbox(
                "Resting ECG Results",
                options=[("Normal", 0), ("ST-T Abnormality", 1), ("Left Ventricular Hypertrophy", 2)],
                format_func=lambda x: x[0])[1]
            thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
            exang = st.selectbox("Exercise Induced Angina", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)

        with col3:
            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                options=[("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)],
                format_func=lambda x: x[0])[1]
            ca = st.selectbox("Number of Major Vessels Colored (0-4)", options=[0, 1, 2, 3, 4])
            thal = st.selectbox(
                "Thalassemia",
                options=[("Normal", 1), ("Fixed Defect", 2), ("Reversible Defect", 3), ("Unknown", 0)],
                format_func=lambda x: x[0])[1]

        st.markdown("")
        predict_btn = st.button("🔍 Predict Heart Disease Risk", use_container_width=True, type="primary")

        if predict_btn:
            patient = {
                "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
                "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            }
            X = pd.DataFrame([[patient[c] for c in feature_columns]], columns=feature_columns)
            X_scaled = scaler.transform(X)

            prediction = model.predict(X_scaled)[0]
            probability = model.predict_proba(X_scaled)[0][1]
            label, css_class, emoji = risk_level(probability)

            st.divider()
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.markdown(f"""
                    <div class="result-card {css_class}">
                        <h3>{emoji} Prediction</h3>
                        <p style="font-size:1.3rem; font-weight:700;">
                            {"Heart Disease Detected" if prediction == 1 else "No Heart Disease"}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
            with res_col2:
                st.markdown(f"""
                    <div class="result-card {css_class}">
                        <h3>📈 Probability</h3>
                        <p style="font-size:1.3rem; font-weight:700;">{probability * 100:.2f}%</p>
                    </div>
                """, unsafe_allow_html=True)
            with res_col3:
                st.markdown(f"""
                    <div class="result-card {css_class}">
                        <h3>⚠️ Risk Level</h3>
                        <p style="font-size:1.3rem; font-weight:700;">{label}</p>
                    </div>
                """, unsafe_allow_html=True)

            st.progress(min(int(probability * 100), 100))
            st.caption(
                "⚕️ This tool provides a data-driven risk estimate for educational purposes only "
                "and is **not** a substitute for professional medical diagnosis."
            )

    # ------------------------------------------------------------------
    # TAB 2: Model Insights
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(f"Best Model: {model_name}")
        comparison_path = os.path.join(MODELS_DIR, "model_comparison.csv")
        if os.path.exists(comparison_path):
            comp_df = pd.read_csv(comparison_path)
            st.dataframe(comp_df.style.highlight_max(axis=0, subset=comp_df.columns[1:], color="lightgreen"),
                         use_container_width=True)

        chart_cols = st.columns(2)
        chart_files = {
            "Confusion Matrix": "confusion_matrix.png",
            "ROC Curve": "roc_curve.png",
            "Feature Importance": "feature_importance.png",
            "Correlation Heatmap": "correlation_heatmap.png",
        }
        for i, (title, fname) in enumerate(chart_files.items()):
            path = os.path.join(SCREENSHOTS_DIR, fname)
            if os.path.exists(path):
                with chart_cols[i % 2]:
                    st.markdown(f"**{title}**")
                    st.image(path, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Dataset Overview
    # ------------------------------------------------------------------
    with tab3:
        df = load_dataset()
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Target Class Distribution**")
            dist_path = os.path.join(SCREENSHOTS_DIR, "target_distribution.png")
            if os.path.exists(dist_path):
                st.image(dist_path, use_container_width=True)
        with col2:
            st.markdown("**Age Distribution by Diagnosis**")
            age_path = os.path.join(SCREENSHOTS_DIR, "age_distribution.png")
            if os.path.exists(age_path):
                st.image(age_path, use_container_width=True)

        st.markdown("**Summary Statistics**")
        st.dataframe(df.describe(), use_container_width=True)


if __name__ == "__main__":
    main()
