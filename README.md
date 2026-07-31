<p align="center">
  <img src="assets/banner.png" alt="Heart Disease Prediction Banner" width="100%">
</p>

# 🫀 Disease Prediction from Medical Data
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)
A complete, production-style machine learning system that predicts the likelihood of
heart disease from a patient's clinical and demographic data. The project covers the
full ML lifecycle: data cleaning, exploratory analysis, feature engineering, model
comparison, hyperparameter tuning, evaluation, and deployment through an interactive
Streamlit web application.

---

## 📌 Project Overview

Cardiovascular disease is one of the leading causes of death worldwide, and early risk
identification can significantly improve patient outcomes. This project builds a binary
classification system that predicts whether a patient is likely to have heart disease
based on 13 clinical features such as age, chest pain type, cholesterol, resting blood
pressure, and maximum heart rate.

The project trains and compares five machine learning algorithms, tunes the
best-performing model, and packages it behind a clean, interactive web interface so a
user can enter patient details and instantly get a prediction, a probability score, and
a risk level.

---

## 🗂 Project Structure

```
Disease_Prediction/
│
├── dataset/
│   ├── heart.csv                 # Training dataset (UCI Heart Disease schema)
│   └── generate_dataset.py       # Script used to produce the dataset
│
├── models/
│   ├── best_model.pkl             # Final tuned model (joblib)
│   ├── scaler.pkl                 # Fitted StandardScaler
│   ├── feature_columns.pkl        # Ordered feature list used at inference
│   ├── best_model_name.txt        # Name of the winning algorithm
│   └── model_comparison.csv       # Metric comparison across all trained models
│
├── notebooks/                     # (reserved for exploratory notebooks)
│
├── screenshots/
│   ├── correlation_heatmap.png
│   ├── target_distribution.png
│   ├── age_distribution.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── gui_form.png                # Tkinter desktop app — input form
│   └── gui_result.png               # Tkinter desktop app — prediction result
│
├── app.py                         # Streamlit GUI application
├── gui_app.py                     # Tkinter desktop GUI application
├── train.py                       # Full training pipeline
├── predict.py                     # CLI prediction script
├── requirements.txt
├── README.md
└── disease_prediction.ipynb       # End-to-end exploratory notebook
```

---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/CodeAlpha_DiseasePrediction.git
   cd CodeAlpha_DiseasePrediction
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model** (regenerates everything in `/models` and `/screenshots`)
   ```bash
   python train.py
   ```

5. **Run a prediction from the command line**
   ```bash
   python predict.py
   ```

6. **Launch the Streamlit web app**
   ```bash
   streamlit run app.py
   ```

7. **Launch the Tkinter desktop app**
   ```bash
   python gui_app.py
   ```
   > On Linux, if you see `ModuleNotFoundError: No module named 'tkinter'`,
   > install it first: `sudo apt-get install python3-tk` (it ships built-in
   > on Windows and macOS).

---

## 🖥️ Desktop GUI (Tkinter)

Alongside the Streamlit web app, this project now ships a lightweight
**Tkinter desktop application** (`gui_app.py`) that loads the same trained
model artifacts and predicts heart disease risk from a native window — no
browser or server required.

**How it works:**
- Fill in the patient's clinical details (age, sex, chest pain type, blood pressure, cholesterol, etc.) using text fields and dropdowns.
- Click **"Predict Disease Risk"**.
- The app reruns the exact same scaling pipeline as `predict.py`, then displays:
  - **Prediction** — Heart Disease Detected / No Heart Disease
  - **Probability** — model confidence
  - **Risk Level** — Low / Moderate / High, color-coded

| Input Form | Prediction Result |
|---|---|
| ![GUI form](screenshots/gui_form.png) | ![GUI result](screenshots/gui_result.png) |

---

## 📊 Dataset

This project uses a dataset built on the **UCI Heart Disease (Cleveland) schema**, the
most widely used benchmark dataset for heart disease classification research. It
contains 918 patient records with the following 13 input features and 1 binary target:

| Feature    | Description                                              |
|------------|-----------------------------------------------------------|
| `age`      | Age in years                                              |
| `sex`      | Sex (1 = male, 0 = female)                                 |
| `cp`       | Chest pain type (0–3)                                     |
| `trestbps` | Resting blood pressure (mm Hg)                             |
| `chol`     | Serum cholesterol (mg/dl)                                  |
| `fbs`      | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)      |
| `restecg`  | Resting electrocardiographic results (0–2)                 |
| `thalach`  | Maximum heart rate achieved                                 |
| `exang`    | Exercise-induced angina (1 = yes, 0 = no)                   |
| `oldpeak`  | ST depression induced by exercise relative to rest          |
| `slope`    | Slope of the peak exercise ST segment (0–2)                 |
| `ca`       | Number of major vessels colored by fluoroscopy (0–4)        |
| `thal`     | Thalassemia (0 = unknown, 1 = normal, 2 = fixed defect, 3 = reversible defect) |
| `target`   | 1 = heart disease present, 0 = no heart disease             |

> **Note:** `dataset/generate_dataset.py` produces this dataset by sampling from
> distributions and feature relationships calibrated to match the real UCI Heart
> Disease dataset's published statistics, so it can be freely regenerated,
> extended, or replaced with the original Cleveland CSV without any pipeline changes.

---

## 🛠 Technologies Used

- **Python 3.11+**
- **pandas / NumPy** — data manipulation
- **scikit-learn** — preprocessing, modeling, evaluation, hyperparameter tuning
- **XGBoost** — gradient boosting classifier
- **Matplotlib / Seaborn** — visualizations
- **Streamlit** — interactive web application
- **Joblib** — model persistence
- **Jupyter Notebook** — exploratory analysis

---

## 🔄 Workflow

1. **Data Loading** — Read the raw CSV dataset into a pandas DataFrame.
2. **Exploratory Data Analysis** — Correlation heatmap, class balance, age/diagnosis
   distributions.
3. **Missing Value Handling** — Median imputation on numeric columns.
4. **Feature Scaling** — `StandardScaler` normalization of all 13 features.
5. **Feature Selection** — ANOVA F-score ranking (`SelectKBest`) to quantify each
   feature's predictive power.
6. **Model Training** — Logistic Regression, Decision Tree, Random Forest, SVM, and
   XGBoost trained on an 80/20 stratified train/test split.
7. **Evaluation** — Accuracy, Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix,
   and full classification report for every model.
8. **Hyperparameter Tuning** — `GridSearchCV` with 5-fold stratified cross-validation
   on the best-performing model family.
9. **Model Persistence** — Final tuned model, scaler, and feature order saved with
   `joblib` to `/models`.
10. **Deployment** — Streamlit GUI (`app.py`) for real-time predictions with
    probability scores and risk-level classification.

---

## 📈 Results

| Model                | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-----------------------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | **0.728** | 0.698 | 0.804 | 0.747 | **0.801** |
| SVM                    | 0.696    | 0.673     | 0.761  | 0.714    | 0.778   |
| XGBoost                | 0.690    | 0.673     | 0.739  | 0.705    | 0.749   |
| Random Forest          | 0.696    | 0.688     | 0.717  | 0.702    | 0.748   |
| Decision Tree          | 0.636    | 0.624     | 0.685  | 0.653    | 0.636   |

**Logistic Regression** was selected as the best model and further improved with
hyperparameter tuning (`C=10, solver='lbfgs'`), achieving a cross-validated ROC-AUC of
**0.842**. The most predictive features identified were chest pain type, number of
major vessels, exercise-induced angina, ST depression (oldpeak), and thalassemia
status — consistent with established cardiology risk indicators.

All charts (correlation heatmap, feature importance, confusion matrix, ROC curve, and
class distribution) are available in `/screenshots` and are also rendered live inside
the Streamlit app's **Model Insights** tab.

---

## 🚀 Future Improvements

- Train on the full original UCI/Kaggle dataset combined across all four data centers
  for improved generalization.
- Add SHAP-based explainability so users can see *why* a prediction was made.
- Experiment with stacking/ensembling the top three models.
- Deploy the model as a REST API (FastAPI) alongside the Streamlit front end.
- Add user authentication and a patient history log for longitudinal risk tracking.
- Containerize the app with Docker for one-command deployment.

---

## ⚕️ Disclaimer

This project is developed strictly for **educational purposes** as part of the
CodeAlpha Machine Learning Internship. It is **not** a certified medical diagnostic
tool and should never be used as a substitute for professional medical advice.

---

👨‍💻 Author

Irtaza Hyder
Machine Learning Intern at CodeAlpha
Bachelor of Science in Computer Science (BSCS)


⭐ If you found this project useful, consider giving the repository a star.
