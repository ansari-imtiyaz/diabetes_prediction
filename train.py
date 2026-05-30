import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# ─── Create folder ─────────────────────────
os.makedirs("model", exist_ok=True)

# ─── Load dataset ─────────────────────────
df = pd.read_csv("data/diabetes.csv")

# ─── Clean data ─────────────────────────
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_cols] = df[zero_cols].replace(0, np.nan)
df.fillna(df.median(numeric_only=True), inplace=True)

# ─── Feature engineering ─────────────────────────
df["BMI_Age"] = df["BMI"] * df["Age"]
df["Glucose_Insulin"] = df["Glucose"] / (df["Insulin"] + 1)
df["Glucose_BMI"] = df["Glucose"] * df["BMI"]

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    "BMI_Age", "Glucose_Insulin", "Glucose_BMI"
]

X = df[FEATURES]
y = df["Outcome"]

# ─── Train-test split ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── Scale data ─────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ─── Models ─────────────────────────
candidates = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    ),
    "LogisticRegression": LogisticRegression(
        C=0.5,
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

print("=" * 60)
print(f"{'Model':<20} {'CV AUC':>10} {'Test AUC':>10} {'Acc':>10}")
print("=" * 60)

best_model = None
best_name = None
best_auc = 0

# ─── Train & evaluate ─────────────────────────
for name, model in candidates.items():

    cv_auc = cross_val_score(
        model, X_train_s, y_train,
        cv=cv,
        scoring="roc_auc"
    ).mean()

    model.fit(X_train_s, y_train)

    y_prob = model.predict_proba(X_test_s)[:, 1]
    y_pred = model.predict(X_test_s)

    test_auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)

    results[name] = {
        "cv_auc": cv_auc,
        "test_auc": test_auc,
        "accuracy": acc
    }

    print(f"{name:<20} {cv_auc:>10.4f} {test_auc:>10.4f} {acc:>10.4f}")

    if test_auc > best_auc:
        best_auc = test_auc
        best_name = name
        best_model = model

print("=" * 60)
print(f"\nBest Model: {best_name} (AUC: {best_auc:.4f})")

# ─── Calibrate model (FIXED) ─────────────────────────
calibrated = CalibratedClassifierCV(best_model, method="sigmoid", cv=5)
calibrated.fit(X_train_s, y_train)

y_prob_cal = calibrated.predict_proba(X_test_s)[:, 1]

print("\nCalibrated Results:")
print("AUC:", roc_auc_score(y_test, y_prob_cal))
print("AP Score:", average_precision_score(y_test, y_prob_cal))
print("\nClassification Report:\n")
print(classification_report(y_test, calibrated.predict(X_test_s)))

# ─── Feature importance ─────────────────────────
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model.coef_[0])

importances = dict(zip(FEATURES, importances))
importances = dict(sorted(importances.items(), key=lambda x: -x[1]))

# ─── Save artifacts ─────────────────────────
joblib.dump(calibrated, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

meta = {
    "best_model": best_name,
    "features": FEATURES,
    "test_auc": round(best_auc, 4),
    "accuracy": round(results[best_name]["accuracy"], 4),
    "importances": {k: float(v) for k, v in importances.items()},
    "all_results": results
}

with open("model/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\n✅ Saved model/model.pkl, model/scaler.pkl, model/meta.json")
