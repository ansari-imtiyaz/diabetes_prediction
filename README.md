# 🩺 Diabetes Risk Analyzer

An advanced diabetes risk prediction tool with multi-model comparison, probability calibration, feature engineering, and an interactive Streamlit UI.

---

##  What’s Better in This Version

| Feature | Before | After |
|---|---|---|
| Models | Random Forest only | RF · Gradient Boosting · Logistic Regression (auto-selects best) |
| Output | Binary (0 / 1) | Calibrated probability score + risk tier |
| Evaluation | Accuracy only | AUC · Accuracy · Cross-validation · Average Precision |
| Features | 8 raw columns | 8 raw + 3 engineered (BMI×Age, Glucose/Insulin, Glucose×BMI) |
| UI | Single result | Feature importance chart, session history, trend chart, health tips |
| Reliability | Uncalibrated | `CalibratedClassifierCV` for trustworthy probabilities |

---

##  Project Structure

```
diabetes_app/
├── app.py              
├── train.py            
├── requirements.txt
├── data/
│   └── diabetes.csv    # Pima Indians Diabetes Dataset (from Kaggle)
└── model/
    ├── model.pkl       # calibrated model
    ├── scaler.pkl      # StandardScaler
    └── meta.json       # Model metadata + feature importances
```

---

##  Instruction to download the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
Download from Kaggle → [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
and place it at `data/diabetes.csv`.

### 3. Train the model
```bash
python train.py
```
This will:
- Compare 3 models with 5-fold stratified cross-validation
- Select the best model by AUC
- Calibrate probabilities with isotonic regression
- Save `model/model.pkl`, `model/scaler.pkl`, `model/meta.json`

### 4. Run the app
```bash
streamlit run app.py
```

---

## Model Pipeline

```
Raw inputs (8 features)
        │
        ▼
Feature engineering (+3 derived features)
        │
        ▼
StandardScaler
        │
        ▼
Model selection via CV (Random Forest / Gradient Boosting / Logistic Regression)
        │
        ▼
CalibratedClassifierCV (isotonic)
        │
        ▼
Calibrated probability + risk tier (Low / Moderate / High)
```

### Engineered features
- `BMI_Age` — interaction term; older high-BMI patients carry more risk
- `Glucose_Insulin` — insulin sensitivity proxy
- `Glucose_BMI` — combined metabolic burden

---

## App Features

- **Sidebar sliders** — intuitive input for all 8 clinical variables
- **Risk gauge** — colour-coded probability (green / amber / red)
- **Feature importance chart** — which inputs drove the prediction
- **Personalised recommendations** — actionable health advice based on inputs
- **Session history table** — track multiple predictions per session
- **Risk trend chart** — visualises how risk changes across readings

---

##  Disclaimer

This tool is for **educational purposes only**. It does not constitute medical advice and should not replace consultation with a qualified healthcare professional.

---

##  Tech Stack

Python · Scikit-learn · Streamlit · Matplotlib · Pandas · NumPy

## Author

Imtiyaz Ansari.
MS - Industrial Mathematics
