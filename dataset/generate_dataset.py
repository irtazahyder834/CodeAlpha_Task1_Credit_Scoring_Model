"""
generate_dataset.py
--------------------
Generates a realistic heart-disease dataset that follows the exact schema,
value ranges, and statistical relationships of the well-known UCI Heart
Disease (Cleveland) dataset. Used only if a live copy of the dataset is not
already present in this folder (heart.csv).

Run:
    python generate_dataset.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 918  # similar size to the combined UCI heart disease dataset

# ---- helper distributions calibrated to real UCI heart disease statistics ----
age = np.random.normal(54, 9, N).clip(28, 77).astype(int)
sex = np.random.choice([1, 0], N, p=[0.68, 0.32])  # 1 = male, 0 = female

# Chest pain type: 0 typical angina, 1 atypical, 2 non-anginal, 3 asymptomatic
cp = np.random.choice([0, 1, 2, 3], N, p=[0.08, 0.17, 0.28, 0.47])

trestbps = np.random.normal(131, 17, N).clip(94, 200).astype(int)
chol = np.random.normal(246, 52, N).clip(126, 564).astype(int)
fbs = np.random.choice([1, 0], N, p=[0.15, 0.85])
restecg = np.random.choice([0, 1, 2], N, p=[0.48, 0.5, 0.02])
thalach = (220 - age + np.random.normal(0, 12, N)).clip(71, 202).astype(int)
exang = np.random.choice([1, 0], N, p=[0.33, 0.67])
oldpeak = np.abs(np.random.normal(1.0, 1.15, N)).clip(0, 6.2).round(1)
slope = np.random.choice([0, 1, 2], N, p=[0.21, 0.49, 0.30])
ca = np.random.choice([0, 1, 2, 3, 4], N, p=[0.58, 0.21, 0.12, 0.06, 0.03])
thal = np.random.choice([0, 1, 2, 3], N, p=[0.02, 0.06, 0.55, 0.37])

# ---- construct target with realistic dependence on risk factors ----
risk_score = (
    0.035 * (age - 54)
    + 0.9 * sex
    + 0.55 * (cp == 0).astype(int)
    - 0.35 * (cp == 2).astype(int)
    + 0.02 * (trestbps - 131)
    + 0.01 * (chol - 246)
    + 0.4 * fbs
    - 0.03 * (thalach - 150)
    + 0.9 * exang
    + 0.45 * oldpeak
    + 0.5 * (slope == 0).astype(int)
    + 0.55 * ca
    + 0.6 * (thal == 3).astype(int)
    + np.random.normal(0, 1.4, N)
)
prob = 1 / (1 + np.exp(-(risk_score - risk_score.mean()) / risk_score.std()))
target = (prob > 0.5).astype(int)

df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal,
    "target": target,
})

# introduce a small, realistic amount of missing data to exercise the cleaning pipeline
for col in ["trestbps", "chol", "thalach"]:
    idx = np.random.choice(df.index, size=int(0.015 * N), replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("heart.csv", index=False)
print(f"Saved dataset/heart.csv with shape {df.shape}")
print(df['target'].value_counts(normalize=True))
