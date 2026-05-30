import streamlit as st
import numpy as np
import joblib
import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
.risk-gauge {
    font-size: 3rem;
    font-weight: 700;
    text-align: center;
    padding: 0.5rem 0;
}
.risk-low  { color: #2ecc71; }
.risk-med  { color: #f39c12; }
.risk-high { color: #e74c3c; }
.metric-card {
    background: #f8f9fa;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    border-left: 4px solid #4a90d9;
}
.tip-box {
    background: #eaf4ff;
    border-left: 4px solid #4a90d9;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("model/model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    with open("model/meta.json") as f:
        meta = json.load(f)
    return model, scaler, meta

model, scaler, meta = load_model()
FEATURES = meta["features"]

# ─── Sidebar inputs ───────────────────────────────────────────────────────────
st.sidebar.title("🩺 Patient Details")

with st.sidebar.expander("ℹ️ About this tool", expanded=False):
    st.write(
        "Trained on the Pima Indian Diabetes dataset (768 patients). "
        "**This tool is for educational purposes only** and does not replace "
        "professional medical advice."
    )
    st.metric("Model", meta["best_model"])
    st.metric("Test AUC", f"{meta['test_auc']:.3f}")
    st.metric("Test Accuracy", f"{meta['accuracy']:.1%}")

st.sidebar.markdown("---")

preg     = st.sidebar.slider("Pregnancies",                     0, 20,  1)
glucose  = st.sidebar.slider("Glucose (mg/dL)",               50, 300, 120)
bp       = st.sidebar.slider("Blood Pressure (mm Hg)",        40, 200,  70)
skin     = st.sidebar.slider("Skin Thickness (mm)",            0, 100,  20)
insulin  = st.sidebar.slider("Insulin (µU/mL)",                0, 900,  80)
bmi      = st.sidebar.slider("BMI (kg/m²)",                10.0, 70.0, 25.0, step=0.1)
dpf      = st.sidebar.slider("Diabetes Pedigree Function",   0.0,  3.0,  0.5, step=0.01)
age      = st.sidebar.slider("Age (years)",                   18, 100,  33)

predict_btn = st.sidebar.button("🔍 Analyze Risk", use_container_width=True)
clear_btn   = st.sidebar.button("🗑️ Clear History",  use_container_width=True)

# ─── Session state ────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if clear_btn:
    st.session_state.history = []

# ─── Prediction logic ─────────────────────────────────────────────────────────
def feature_engineer(p, g, b, s, ins, bm, d, a):
    return np.array([[
        p, g, b, s, ins, bm, d, a,
        bm * a,          # BMI_Age
        g / (ins + 1),   # Glucose_Insulin
        g * bm,          # Glucose_BMI
    ]])

def get_risk_label(prob):
    if prob < 0.30: return "Low", "risk-low",  "✅"
    if prob < 0.60: return "Moderate", "risk-med", "⚠️"
    return "High", "risk-high", "🚨"

def health_tips(prob, glucose, bmi, bp):
    tips = []
    if glucose > 140:
        tips.append("🍬 Your glucose level is elevated. Consider reducing sugary foods and refined carbs.")
    if bmi >= 30:
        tips.append("⚖️ BMI indicates obesity. Even a 5–10% weight loss can significantly reduce diabetes risk.")
    elif bmi >= 25:
        tips.append("⚖️ BMI is in the overweight range. Regular physical activity can help reach a healthy weight.")
    if bp >= 90:
        tips.append("❤️ Blood pressure is high. Reduce sodium intake and consider aerobic exercise.")
    if prob >= 0.6:
        tips.append("🏥 Please consult a healthcare professional for a comprehensive evaluation.")
    if prob >= 0.3:
        tips.append("🏃 Regular exercise (150 min/week of moderate activity) reduces diabetes risk by ~30%.")
    tips.append("💧 Stay hydrated and prioritise 7–9 hours of sleep per night.")
    return tips

# ─── Main layout ──────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Risk Analyzer")
st.caption(f"Model: **{meta['best_model']}** · AUC: **{meta['test_auc']}** · For educational use only")

if predict_btn:
    raw = feature_engineer(preg, glucose, bp, skin, insulin, bmi, dpf, age)
    scaled = scaler.transform(raw)
    prob = model.predict_proba(scaled)[0, 1]
    label, css_class, emoji = get_risk_label(prob)

    st.session_state.history.append({
        "time":    datetime.now().strftime("%H:%M:%S"),
        "glucose": glucose, "bmi": bmi, "age": age,
        "prob":    round(prob, 4), "label": label,
    })

    # ── Result columns ─────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Risk Score")
        st.markdown(
            f'<div class="risk-gauge {css_class}">{emoji} {prob:.1%}</div>',
            unsafe_allow_html=True,
        )
        st.progress(float(prob))
        st.markdown(f"**Risk Level: {label}**")

        # Confidence context
        st.markdown("---")
        st.markdown("#### Key Metrics")
        m1, m2, m3 = st.columns(3)
        m1.metric("Glucose",  f"{glucose} mg/dL",
                  delta="High" if glucose > 140 else "Normal",
                  delta_color="inverse" if glucose > 140 else "normal")
        m2.metric("BMI", f"{bmi:.1f}",
                  delta="High" if bmi >= 30 else ("OK" if bmi < 25 else "↑"),
                  delta_color="inverse" if bmi >= 30 else "normal")
        m3.metric("Age", f"{age} yrs")

    with col2:
        st.subheader("Feature Impact")
        # Simple bar chart of input values vs feature importances
        imp = meta["importances"]
        base_names = {
            "Pregnancies": preg, "Glucose": glucose, "BloodPressure": bp,
            "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": dpf, "Age": age,
        }
        feat_imp_df = pd.DataFrame([
            {"Feature": k.replace("DiabetesPedigreeFunction", "DPF"),
             "Importance": v}
            for k, v in imp.items()
            if k in base_names or k in ["BMI_Age", "Glucose_Insulin", "Glucose_BMI"]
        ]).head(8).sort_values("Importance")

        fig, ax = plt.subplots(figsize=(5, 3.5))
        colors = ["#e74c3c" if v > feat_imp_df["Importance"].median()
                  else "#4a90d9" for v in feat_imp_df["Importance"]]
        ax.barh(feat_imp_df["Feature"], feat_imp_df["Importance"], color=colors)
        ax.set_xlabel("Importance", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        red_p  = mpatches.Patch(color="#e74c3c", label="Above median")
        blue_p = mpatches.Patch(color="#4a90d9", label="Below median")
        ax.legend(handles=[red_p, blue_p], fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ── Health tips ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💡 Personalised Recommendations")
    tips = health_tips(prob, glucose, bmi, bp)
    for tip in tips:
        st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)

else:
    st.info("👈 Adjust the patient details in the sidebar and click **Analyze Risk**.")

    # Show feature importance on first load
    if meta.get("importances"):
        st.subheader("Top Predictive Features")
        imp_df = pd.DataFrame([
            {"Feature": k.replace("DiabetesPedigreeFunction", "DPF"),
             "Importance (%)": round(v * 100, 2)}
            for k, v in list(meta["importances"].items())[:8]
        ])
        st.bar_chart(imp_df.set_index("Feature"))

# ─── Prediction history ───────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.subheader("📋 Session History")
    hist_df = pd.DataFrame(st.session_state.history)
    hist_df["prob"] = hist_df["prob"].apply(lambda x: f"{x:.1%}")

    def style_label(val):
        colors = {"Low": "#2ecc71", "Moderate": "#f39c12", "High": "#e74c3c"}
        return f"color: {colors.get(val, 'inherit')}; font-weight: bold"

    st.dataframe(
        hist_df.rename(columns={
            "time": "Time", "glucose": "Glucose", "bmi": "BMI",
            "age": "Age", "prob": "Risk Score", "label": "Level",
        }).style.applymap(style_label, subset=["Level"]),
        use_container_width=True,
        hide_index=True,
    )

    # Trend chart if multiple readings
    if len(st.session_state.history) > 1:
        st.subheader("📈 Risk Trend")
        trend_df = pd.DataFrame(st.session_state.history)
        trend_df["prob_float"] = trend_df["prob"]
        fig2, ax2 = plt.subplots(figsize=(8, 2.5))
        ax2.plot(range(len(trend_df)), trend_df["prob_float"],
                 marker="o", color="#4a90d9", linewidth=2)
        ax2.axhline(0.6, color="#e74c3c", linestyle="--", alpha=0.5, label="High threshold")
        ax2.axhline(0.3, color="#f39c12", linestyle="--", alpha=0.5, label="Moderate threshold")
        ax2.set_ylabel("Risk Probability")
        ax2.set_xticks(range(len(trend_df)))
        ax2.set_xticklabels([r["time"] for r in st.session_state.history], rotation=30)
        ax2.set_ylim(0, 1)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)
