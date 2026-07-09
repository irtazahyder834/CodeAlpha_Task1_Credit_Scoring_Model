"""
train.py
========
End-to-end training pipeline for the Disease Prediction (Heart Disease) project.

Pipeline stages
---------------
1. Load raw dataset
2. Exploratory checks + missing value handling
3. Encode categorical features / scale numeric features
4. Feature selection
5. Train multiple candidate models
6. Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
7. Hyperparameter tuning of the best-performing model family
8. Persist the final model, scaler and feature list with joblib
9. Save evaluation charts (confusion matrix, ROC curve, feature importance,
   correlation heatmap, class distribution) to /screenshots

Run:
    python train.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
DATASET_PATH = os.path.join("dataset", "heart.csv")
MODELS_DIR = "models"
SCREENSHOTS_DIR = "screenshots"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
TARGET_COLUMN = "target"
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from disk."""
    df = pd.read_csv(path)
    print(f"[INFO] Loaded dataset with shape: {df.shape}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing numeric values using the median (robust to outliers)."""
    missing_before = df.isnull().sum().sum()
    imputer = SimpleImputer(strategy="median")
    df[NUMERIC_COLUMNS] = imputer.fit_transform(df[NUMERIC_COLUMNS])
    print(f"[INFO] Missing values handled: {missing_before} -> {df.isnull().sum().sum()}")
    return df


def plot_eda(df: pd.DataFrame):
    """Generate and save exploratory data analysis charts."""
    # Correlation heatmap
    plt.figure(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "correlation_heatmap.png"))
    plt.close()

    # Target distribution
    plt.figure(figsize=(6, 5))
    sns.countplot(x=TARGET_COLUMN, data=df, palette="Set2")
    plt.title("Target Class Distribution (0 = No Disease, 1 = Disease)")
    plt.xlabel("Heart Disease")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "target_distribution.png"))
    plt.close()

    # Age distribution split by target
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="age", hue=TARGET_COLUMN, kde=True, multiple="stack", palette="Set1")
    plt.title("Age Distribution by Diagnosis")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "age_distribution.png"))
    plt.close()

    print("[INFO] EDA charts saved to /screenshots")


def build_features(df: pd.DataFrame):
    """Scale numeric features and perform feature selection."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Feature selection - keep all but rank by ANOVA F-score for reporting/importance
    selector = SelectKBest(score_func=f_classif, k="all")
    selector.fit(X_scaled, y)
    scores = pd.Series(selector.scores_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("[INFO] Feature importance (ANOVA F-score):")
    print(scores)

    return X_scaled, y, scaler, scores


def get_candidate_models():
    """Return a dictionary of candidate models to compare."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=200),
        "SVM": SVC(probability=True, random_state=42),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            use_label_encoder=False, eval_metric="logloss", random_state=42
        )
    return models


def evaluate_model(name, model, X_test, y_test):
    """Compute and print the full metric suite for a fitted model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    print(f"\n[RESULT] {name}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"    {k}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "confusion_matrix.png"))
    plt.close()


def plot_roc_curve(y_test, y_proba, name, auc_score):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})", color="darkorange")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Best Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "roc_curve.png"))
    plt.close()


def plot_feature_importance(scores: pd.Series):
    plt.figure(figsize=(8, 6))
    scores.sort_values().plot(kind="barh", color="teal")
    plt.title("Feature Importance (ANOVA F-score)")
    plt.xlabel("Score")
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "feature_importance.png"))
    plt.close()


def tune_best_model(best_name, X_train, y_train):
    """Run GridSearchCV hyperparameter tuning on the winning model family."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    param_grids = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None],
             "min_samples_split": [2, 5]},
        ),
        "SVM": (
            SVC(probability=True, random_state=42),
            {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]},
        ),
    }
    if XGB_AVAILABLE:
        param_grids["XGBoost"] = (
            XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
            {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1, 0.2]},
        )

    base_model, grid = param_grids[best_name]
    search = GridSearchCV(base_model, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"\n[INFO] Best hyperparameters for {best_name}: {search.best_params_}")
    print(f"[INFO] Best CV ROC-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def main():
    df = load_data(DATASET_PATH)
    df = handle_missing_values(df)
    plot_eda(df)

    X, y, scaler, importance_scores = build_features(df)
    plot_feature_importance(importance_scores)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = get_candidate_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        metrics, y_pred, y_proba = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\n================ MODEL COMPARISON ================")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)

    best_name = results_df.iloc[0]["Model"]
    print(f"\n[INFO] Best baseline model: {best_name}")

    # Hyperparameter tuning on the winning model family
    tuned_model = tune_best_model(best_name, X_train, y_train)
    metrics, y_pred, y_proba = evaluate_model(f"{best_name} (Tuned)", tuned_model, X_test, y_test)

    plot_confusion_matrix(y_test, y_pred, f"{best_name} (Tuned)")
    plot_roc_curve(y_test, y_proba, f"{best_name} (Tuned)", metrics["ROC-AUC"])

    # Persist final artifacts
    joblib.dump(tuned_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(MODELS_DIR, "feature_columns.pkl"))

    with open(os.path.join(MODELS_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    print(f"\n[SUCCESS] Best model '{best_name}' saved to {MODELS_DIR}/best_model.pkl")
    print("[SUCCESS] Training pipeline completed.")


if __name__ == "__main__":
    main()
