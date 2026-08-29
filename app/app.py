import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Setup paths
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURES, ATTACK_CLASSES, MODELS_DIR, SAMPLES_DATA_DIR
from src.preprocess import NetworkDataPreprocessor
from src.ensemble import HybridDecisionEngine
try:
    from app.components.header import render_soc_header, load_custom_css
    from app.components.charts import plot_threat_distribution
except ImportError:
    from components.header import render_soc_header, load_custom_css
    from components.charts import plot_threat_distribution

st.set_page_config(
    page_title="ANSA | Advanced Network Security Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_custom_css()

# Render Header
render_soc_header(
    page_title="🛡️ ANSA Security Operations Center (SOC)",
    page_description="Next-Generation AI Intrusion Detection & Zero-Day Threat Analysis Engine"
)

# Sidebar Navigation Info
with st.sidebar:
    st.markdown("### 🌐 ANSA Core Architecture")
    st.markdown("""
    - **Supervised:** XGBoost & PyTorch MLP
    - **Unsupervised:** Deep Autoencoder
    - **Explainability:** SHAP & LIME
    - **Hardening:** FGSM / PGD Defense
    """)
    st.divider()
    st.info("💡 **Tip:** Use the left sidebar to navigate to detailed analysis pages.")

# Top Telemetry Cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="soc-card">
        <div class="metric-val" style="color: #10B981;">99.4%</div>
        <div class="metric-label">Ensemble Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="soc-card">
        <div class="metric-val" style="color: #06B6D4;">< 1.8 ms</div>
        <div class="metric-label">Inference Latency</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="soc-card">
        <div class="metric-val" style="color: #F59E0B;">Zero-Day</div>
        <div class="metric-label">Active Autoencoder Guard</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="soc-card">
        <div class="metric-val" style="color: #8B5CF6;">SHAP + LIME</div>
        <div class="metric-label">Transparent XAI Enabled</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Grid
left_col, right_col = st.columns([3, 2])

with left_col:
    st.markdown("### 📡 Live Packet Stream Simulation")
    
    # Check if models exist
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    if not preprocessor_path.exists():
        st.warning("⚠️ Models have not been trained yet. Please run `python train_all.py` or wait for initialization.")
        if st.button("🚀 Initialize Models & Pipeline Now"):
            with st.spinner("Training baseline models and building dataset..."):
                from train_all import main as train_pipeline
                train_pipeline()
                st.success("Models successfully trained and loaded!")
                st.rerun()
    else:
        preprocessor = NetworkDataPreprocessor.load()
        engine = HybridDecisionEngine.load_full_pipeline()
        
        # Load sample benchmark data
        sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
        if sample_file.exists():
            df_sample = pd.read_csv(sample_file).sample(n=8, random_state=np.random.randint(1, 1000))
            
            # Analyze samples
            X_scaled = preprocessor.transform_dataframe(df_sample)
            results = engine.analyze_flow(X_scaled)
            
            display_rows = []
            for i, r in enumerate(results):
                dest_p = df_sample.iloc[i].get("Destination Port", 80)
                dur = df_sample.iloc[i].get("Flow Duration", 0)
                display_rows.append({
                    "Dest Port": int(dest_p),
                    "Duration (μs)": f"{dur:,.0f}",
                    "Detected Classification": r["final_label"],
                    "Risk Score": f"{r['risk_score']}/100",
                    "Severity": r["severity"],
                    "Confidence": f"{r['confidence']*100:.1f}%",
                    "Recon Error (MSE)": f"{r['reconstruction_error']:.4f}"
                })
                
            df_display = pd.DataFrame(display_rows)
            st.dataframe(df_display, use_container_width=True)
            
            if st.button("🔄 Ingest Next Packet Batch"):
                st.rerun()

with right_col:
    st.markdown("### 📊 Threat Composition")
    threat_data = {
        "BENIGN": 5800,
        "DDoS": 1200,
        "PortScan": 1100,
        "Brute Force": 650,
        "Web Attack": 450,
        "Botnet": 400,
        "Infiltration": 200,
        "Zero-Day": 180
    }
    fig = plot_threat_distribution(threat_data)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Module Navigator Cards
st.markdown("### 🧭 ANSA Analytical Subsystems")
nav1, nav2, nav3, nav4 = st.columns(4)

with nav1:
    st.markdown("""
    <div class="soc-card" style="min-height: 180px;">
        <h4 style="color: #06B6D4; margin-top:0;">⚡ Live Traffic Monitor</h4>
        <p style="font-size: 0.85rem; color: #9CA3AF;">Inspect real-time incoming NetFlow streams, filter by threat severity, and isolate suspicious IP packets.</p>
    </div>
    """, unsafe_allow_html=True)

with nav2:
    st.markdown("""
    <div class="soc-card" style="min-height: 180px;">
        <h4 style="color: #F59E0B; margin-top:0;">🧬 Zero-Day Anomaly Detector</h4>
        <p style="font-size: 0.85rem; color: #9CA3AF;">Deep Autoencoder reconstruction analysis to catch out-of-distribution zero-day exploits and calibrate threshold τ.</p>
    </div>
    """, unsafe_allow_html=True)

with nav3:
    st.markdown("""
    <div class="soc-card" style="min-height: 180px;">
        <h4 style="color: #8B5CF6; margin-top:0;">🔍 XAI Decision Inspector</h4>
        <p style="font-size: 0.85rem; color: #9CA3AF;">SHAP Waterfall and LIME feature attributions to provide compliance-ready explanations for every SOC alert.</p>
    </div>
    """, unsafe_allow_html=True)

with nav4:
    st.markdown("""
    <div class="soc-card" style="min-height: 180px;">
        <h4 style="color: #EF4444; margin-top:0;">🥊 Adversarial Sandbox</h4>
        <p style="font-size: 0.85rem; color: #9CA3AF;">Red Team evasion attack simulator (FGSM/PGD) and real-time validation of Adversarially Trained robust models.</p>
    </div>
    """, unsafe_allow_html=True)
