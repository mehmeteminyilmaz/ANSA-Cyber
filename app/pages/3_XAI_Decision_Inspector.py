import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Setup paths
APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURES, ATTACK_CLASSES, MODELS_DIR, SAMPLES_DATA_DIR
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import XGBoostClassifierWrapper
from src.xai_engine import XAIEngine
try:
    from app.components.header import render_soc_header, load_custom_css
except ImportError:
    from components.header import render_soc_header, load_custom_css

st.set_page_config(page_title="XAI Decision Inspector | ANSA", page_icon="🔍", layout="wide")
load_custom_css()

render_soc_header(
    page_title="🔍 Explainable AI (XAI) Decision Inspector",
    page_description="Transparent Shapley Values & LIME Local Surrogate Rules for SOC Incident Response"
)

if not (MODELS_DIR / "xgboost_model.joblib").exists():
    st.error("⚠️ Models not trained yet. Run `python train_all.py` first.")
    st.stop()

preprocessor = NetworkDataPreprocessor.load()
xgb = XGBoostClassifierWrapper.load()

# Load sample benchmark dataset
sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
if sample_file.exists():
    df_raw = pd.read_csv(sample_file)
else:
    from src.data_loader import generate_synthetic_cicids2017
    df_raw = generate_synthetic_cicids2017(n_samples=500)

X_scaled = preprocessor.transform_dataframe(df_raw)

# Initialize XAI Engine with caching
@st.cache_resource
def get_xai_engine():
    bg_sample = X_scaled[:100]
    return XAIEngine(model=xgb, background_data=bg_sample, feature_names=list(FEATURES), class_names=list(ATTACK_CLASSES), model_type="tree")

with st.spinner("Initializing SHAP TreeExplainer & LIME surrogate engine..."):
    xai = get_xai_engine()

# Incident Flow Selector
col_sel1, col_sel2 = st.columns([2, 1])
with col_sel1:
    selected_attack_type = st.selectbox(
        "Select Attack Scenario to Explain",
        [c for c in ATTACK_CLASSES if c != "BENIGN"] + ["BENIGN"]
    )

# Filter samples of that class
mask = df_raw["Label"] == selected_attack_type
df_class_samples = df_raw[mask]
if df_class_samples.empty:
    sample_idx = 0
else:
    sample_idx = df_class_samples.index[0]

sample_row = df_raw.iloc[sample_idx]
sample_vec = X_scaled[sample_idx:sample_idx+1]

# Run Supervised Prediction
predicted_idx = int(xgb.predict(sample_vec)[0])
predicted_class = ATTACK_CLASSES[predicted_idx]
probs = xgb.predict_proba(sample_vec)[0]

# Display Incident Summary Card
st.markdown("### 📋 Security Incident Summary")
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.metric("Ground Truth Label", sample_row.get("Label", "Unknown"))
with s2:
    st.metric("AI Predicted Class", predicted_class)
with s3:
    st.metric("Model Confidence", f"{probs[predicted_idx]*100:.1f}%")
with s4:
    st.metric("Dest Port", int(sample_row.get("Destination Port", 80)))

st.divider()

# XAI Visuals
left_c, right_c = st.columns([3, 2])

with left_c:
    st.markdown("### 📊 SHAP Feature Attribution Waterfall")
    shap_exp = xai.explain_flow_shap(sample_vec, target_class_idx=predicted_idx, top_k=8)
    fig_shap = xai.generate_waterfall_figure(shap_exp)
    st.plotly_chart(fig_shap, use_container_width=True)

with right_c:
    st.markdown("### ⚖️ Top Driving Network Flow Factors")
    top_features = shap_exp["top_features"]
    
    for f in top_features[:5]:
        is_pos = f["shap_value"] > 0
        color = "#EF4444" if is_pos else "#10B981"
        icon = "🔺" if is_pos else "🔻"
        st.markdown(f"""
        <div style="background: rgba(31, 41, 55, 0.5); border-left: 4px solid {color}; padding: 0.75rem 1rem; border-radius: 6px; margin-bottom: 0.5rem;">
            <div style="display: flex; justify-content: space-between; font-weight: 700;">
                <span>{icon} {f['feature']}</span>
                <span style="color: {color};">SHAP: {f['shap_value']:+.4f}</span>
            </div>
            <div style="font-size: 0.8rem; color: #9CA3AF; margin-top: 0.25rem;">
                Scaled Value: {f['feature_value']:.2f} | <em>{f['impact']}</em>
            </div>
        </div>
        """, unsafe_allow_html=True)

# LIME Local Surrogate Rules Section
st.markdown("### 🧪 LIME Local Interpretable Surrogate Analysis")
with st.spinner("Computing LIME perturbation rules..."):
    lime_rules = xai.explain_flow_lime(sample_vec, xgb.predict_proba, top_k=6)

lime_cols = st.columns(len(lime_rules[:4]))
for idx, (rule, weight) in enumerate(lime_rules[:4]):
    with lime_cols[idx]:
        st.markdown(f"""
        <div class="soc-card" style="padding: 0.75rem;">
            <div style="font-size: 0.75rem; color: #9CA3AF;">LIME Rule #{idx+1}</div>
            <div style="font-size: 0.85rem; font-weight: 600; color: #F3F4F6; margin: 0.25rem 0;">{rule}</div>
            <div style="font-size: 0.85rem; font-weight: 700; color: {'#EF4444' if weight > 0 else '#10B981'};">Weight: {weight:+.4f}</div>
        </div>
        """, unsafe_allow_html=True)
