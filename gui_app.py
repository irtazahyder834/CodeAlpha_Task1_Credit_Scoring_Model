"""
gui_app.py
==========
Tkinter desktop GUI for the Heart Disease Prediction Model.

Loads the trained model artifacts from /models and lets the user enter a
patient's clinical details in a simple form. Clicking "Predict" shows the
predicted diagnosis, the predicted probability, and a colour-coded risk
level, using the exact same pipeline as predict.py.

Usage:
    python gui_app.py
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import pandas as pd

MODELS_DIR = "models"

BG_COLOR = "#0f172a"
CARD_COLOR = "#1e293b"
ACCENT_COLOR = "#f472b6"
TEXT_COLOR = "#e2e8f0"
MUTED_COLOR = "#94a3b8"

RISK_COLORS = {
    "Low Risk": "#22c55e",
    "Moderate Risk": "#f59e0b",
    "High Risk": "#ef4444",
}


def load_artifacts():
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    features_path = os.path.join(MODELS_DIR, "feature_columns.pkl")

    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(features_path)):
        messagebox.showerror(
            "Model Not Found",
            "Trained model artifacts not found. Please run your training script first.",
        )
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(features_path)
    return model, scaler, feature_columns


def risk_level(probability: float) -> str:
    if probability < 0.35:
        return "Low Risk"
    elif probability < 0.65:
        return "Moderate Risk"
    else:
        return "High Risk"


def predict_single(model, scaler, feature_columns, patient_dict: dict):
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


class DiseasePredictionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        
        # Explicitly ensure the standard OS window borders and title bar are active
        self.overrideredirect(False)
        
        self.title("Heart Disease Prediction")
        self.geometry("560x780")
        self.configure(bg=BG_COLOR)
        
        # CHANGED: Changed to True, True to enable the Maximize / Full Screen capability 
        self.resizable(True, True)

        # Center the window on the screen
        self.update_idletasks()
        width = self.winfo_width()
        height = self.winfo_height()
        x = (self.winfo_screenwidth() // 2) - (width // 2)
        y = (self.winfo_screenheight() // 2) - (height // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")

        self.model, self.scaler, self.feature_columns = load_artifacts()

        self.entries = {}
        self.combo_maps = {}
        self._build_ui()

    def _build_ui(self):
        # 1. Header Frame
        header = tk.Frame(self, bg=BG_COLOR)
        header.pack(side="top", fill="x", padx=24, pady=(20, 10))

        tk.Label(
            header, text="❤️ Heart Disease Prediction", font=("Segoe UI", 20, "bold"),
            bg=BG_COLOR, fg=TEXT_COLOR,
        ).pack(anchor="w")
        tk.Label(
            header, text="Enter patient details to predict heart disease risk",
            font=("Segoe UI", 10), bg=BG_COLOR, fg=MUTED_COLOR,
        ).pack(anchor="w", pady=(2, 0))

        # 2. Result Frame (Stays anchored beautifully at the bottom)
        self.result_frame = tk.LabelFrame(
            self, text=" Prediction Result ", font=("Segoe UI", 10, "bold"),
            bg=BG_COLOR, fg=ACCENT_COLOR, padx=15, pady=15, relief="solid", bd=1
        )
        self.result_frame.pack(side="bottom", fill="x", padx=24, pady=(10, 24))

        self.result_label = tk.Label(
            self.result_frame, text="Click 'Predict Disease Risk' below to view analysis.", 
            font=("Segoe UI", 12, "bold"), bg=BG_COLOR, fg=MUTED_COLOR, 
            justify="left", anchor="w"
        )
        self.result_label.pack(fill="x")

        # 3. Form Scrollable Canvas Area (Middle section)
        canvas_container = tk.Frame(self, bg=BG_COLOR)
        canvas_container.pack(side="top", fill="both", expand=True, padx=24, pady=5)

        self.canvas = tk.Canvas(canvas_container, bg=BG_COLOR, highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_container, orient="vertical", command=self.canvas.yview)
        
        # Inner card holder for layout alignment
        card = tk.Frame(self.canvas, bg=CARD_COLOR, padx=20, pady=20)
        
        # Configure window frame object adjustments inside the canvas
        card_window = self.canvas.create_window((0, 0), window=card, anchor="nw", width=490)
        self.canvas.configure(yscrollcommand=scrollbar.set)

        # Update scroll bound calculations automatically
        card.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Global Platform Mouse Scroll bindings
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="white", background="white")

        fields = [
            ("age", "Age (years)", "entry", None, "58"),
            ("sex", "Sex", "combo", {"Male": 1, "Female": 0}, "Male"),
            ("cp", "Chest Pain Type (0-3)", "combo", {"0": 0, "1": 1, "2": 2, "3": 3}, "0"),
            ("trestbps", "Resting Blood Pressure (mm Hg)", "entry", None, "145"),
            ("chol", "Serum Cholesterol (mg/dl)", "entry", None, "233"),
            ("fbs", "Fasting Blood Sugar > 120 mg/dl", "combo", {"Yes": 1, "No": 0}, "Yes"),
            ("restecg", "Resting ECG Results (0-2)", "combo", {"0": 0, "1": 1, "2": 2}, "0"),
            ("thalach", "Max Heart Rate Achieved", "entry", None, "150"),
            ("exang", "Exercise Induced Angina", "combo", {"Yes": 1, "No": 0}, "No"),
            ("oldpeak", "ST Depression (Oldpeak)", "entry", None, "2.3"),
            ("slope", "Slope of Peak Exercise ST Segment (0-2)", "combo", {"0": 0, "1": 1, "2": 2}, "0"),
            ("ca", "Number of Major Vessels (0-4)", "combo", {str(i): i for i in range(5)}, "0"),
            ("thal", "Thalassemia (0-3)", "combo", {str(i): i for i in range(4)}, "1"),
        ]

        for key, label, kind, options, default in fields:
            row = tk.Frame(card, bg=CARD_COLOR)
            row.pack(fill="x", pady=6)

            tk.Label(
                row, text=label, font=("Segoe UI", 10), bg=CARD_COLOR, fg=TEXT_COLOR,
                width=28, anchor="w", wraplength=230, justify="left",
            ).pack(side="left")

            if kind == "entry":
                var = tk.StringVar(value=default)
                entry = tk.Entry(row, textvariable=var, font=("Segoe UI", 10),
                                 bg="white", fg="#0f172a", relief="flat", width=14)
                entry.pack(side="right", ipady=4)
                self.entries[key] = var
            else:
                self.combo_maps[key] = options
                var = tk.StringVar(value=default)
                combo = ttk.Combobox(row, textvariable=var, values=list(options.keys()),
                                     state="readonly", width=12, font=("Segoe UI", 10))
                combo.pack(side="right")
                self.entries[key] = var

        predict_btn = tk.Button(
            card, text="Predict Disease Risk", font=("Segoe UI", 11, "bold"),
            bg=ACCENT_COLOR, fg="#0f172a", relief="flat", padx=10, pady=10,
            activebackground="#ec4899", cursor="hand2",
            command=self.on_predict,
        )
        predict_btn.pack(fill="x", pady=(16, 0))

    def _on_mousewheel(self, event):
        if event.num == 4:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(1, "units")
        else:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def on_predict(self):
        try:
            patient = {}
            for col in self.feature_columns:
                if col not in self.entries:
                    raise KeyError(f"Missing field mapping for entry column: {col}")
                
                raw = self.entries[col].get()
                if col in self.combo_maps:
                    patient[col] = float(self.combo_maps[col][raw])
                else:
                    patient[col] = float(raw)
        except (ValueError, KeyError):
            messagebox.showerror("Invalid Input", "Please make sure all fields contain valid numerical values.")
            return

        try:
            result = predict_single(self.model, self.scaler, self.feature_columns, patient)
        except Exception as exc:
            messagebox.showerror("Prediction Error", f"An unexpected processing error occurred:\n{str(exc)}")
            return

        color = RISK_COLORS.get(result["risk_level"], TEXT_COLOR)
        text = (
            f"Prediction: {result['prediction']}\n"
            f"Probability: {result['probability'] * 100:.2f}%\n"
            f"Risk Level: {result['risk_level']}"
        )
        self.result_label.config(text=text, fg=color)


if __name__ == "__main__":
    app = DiseasePredictionApp()
    app.mainloop()