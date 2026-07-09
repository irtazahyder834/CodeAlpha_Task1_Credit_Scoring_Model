"""
predict.py
==========
Command-line interface for making heart disease predictions with the
trained model saved in /models.

Usage (interactive):
    python predict.py

Usage (arguments):
    python predict.py --age 58 --sex 1 --cp 0 --trestbps 145 --chol 233 \
        --fbs 1 --restecg 0 --thalach 150 --exang 0 --oldpeak 2.3 \
        --slope 0 --ca 0 --thal 1
"""

import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = "models"


def load_artifacts():
    """Load the trained model, scaler and feature order from disk."""
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    features_path = os.path.join(MODELS_DIR, "feature_columns.pkl")

    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        print("[ERROR] Trained model not found. Please run `python train.py` first.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(features_path)
    return model, scaler, feature_columns


def risk_level(probability: float) -> str:
    """Map a predicted probability to a human-readable risk band."""
    if probability < 0.35:
        return "Low Risk"
    elif probability < 0.65:
        return "Moderate Risk"
    else:
        return "High Risk"


def predict_single(model, scaler, feature_columns, patient_dict: dict):
    """Run a prediction for a single patient represented as a dict."""
    ordered_values = [patient_dict[col] for col in feature_columns]
    X = pd.DataFrame([ordered_values], columns=feature_columns)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    return {
        "prediction": "Heart Disease Detected" if prediction == 1 else "No Heart Disease",
        "probability": round(float(probability), 4),
        "risk_level": risk_level(probability),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Predict heart disease risk for a patient.")
    parser.add_argument("--age", type=float)
    parser.add_argument("--sex", type=int, choices=[0, 1])
    parser.add_argument("--cp", type=int, choices=[0, 1, 2, 3])
    parser.add_argument("--trestbps", type=float)
    parser.add_argument("--chol", type=float)
    parser.add_argument("--fbs", type=int, choices=[0, 1])
    parser.add_argument("--restecg", type=int, choices=[0, 1, 2])
    parser.add_argument("--thalach", type=float)
    parser.add_argument("--exang", type=int, choices=[0, 1])
    parser.add_argument("--oldpeak", type=float)
    parser.add_argument("--slope", type=int, choices=[0, 1, 2])
    parser.add_argument("--ca", type=int, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--thal", type=int, choices=[0, 1, 2, 3])
    return parser.parse_args()


def interactive_input(feature_columns):
    """Prompt the user for each feature value on the command line."""
    prompts = {
        "age": "Age (years)",
        "sex": "Sex (1 = Male, 0 = Female)",
        "cp": "Chest Pain Type (0-3)",
        "trestbps": "Resting Blood Pressure (mm Hg)",
        "chol": "Serum Cholesterol (mg/dl)",
        "fbs": "Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No)",
        "restecg": "Resting ECG Results (0-2)",
        "thalach": "Maximum Heart Rate Achieved",
        "exang": "Exercise Induced Angina (1 = Yes, 0 = No)",
        "oldpeak": "ST Depression (Oldpeak)",
        "slope": "Slope of Peak Exercise ST Segment (0-2)",
        "ca": "Number of Major Vessels Colored (0-4)",
        "thal": "Thalassemia (0-3)",
    }
    patient = {}
    print("\nPlease enter the patient's details:\n")
    for col in feature_columns:
        val = input(f"{prompts[col]}: ")
        patient[col] = float(val)
    return patient


def main():
    model, scaler, feature_columns = load_artifacts()
    args = parse_args()
    provided = {k: v for k, v in vars(args).items() if v is not None}

    if len(provided) == len(feature_columns):
        patient = provided
    else:
        patient = interactive_input(feature_columns)

    result = predict_single(model, scaler, feature_columns, patient)

    print("\n================ PREDICTION RESULT ================")
    print(f"Prediction  : {result['prediction']}")
    print(f"Probability : {result['probability'] * 100:.2f}%")
    print(f"Risk Level  : {result['risk_level']}")
    print("=====================================================")


if __name__ == "__main__":
    main()
