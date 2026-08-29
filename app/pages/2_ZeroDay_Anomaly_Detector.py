import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path
import plotly.express as px
from sklearn.decomposition import PCA

# Setup paths
APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURES, ATTACK_CLASSES, MODELS_DIR, SAMPLES_DATA_DIR
from src.preprocess import NetworkDataPreprocessor
from src.models.autoencoder import AutoencoderAnomalyDetector
try:
    from app.components.header import render_soc_header, load_custom_css
    from app.components.charts import plot_reconstruction_error_distribution
except ImportError:
    from components.header import render_soc_header, load_custom_css
    from components.charts import plot_reconstruction_error_distribution

st.set_page_config(page_title="Zero-Day Anomaly Detector | ANSA", page_icon="🧬", layout="wide")
load_custom_css()

render_soc_header(
    page_title="🧬 Zero-Day Anomaly Detection Engine",
    page_description="Unsupervised Deep Autoencoder Reconstruction Loss & Dynamic Threshold Calibration"
)

has_ae = (MODELS_DIR / "autoencoder.pt").exists() or (MODELS_DIR / "autoencoder.joblib").exists()
if not has_ae:
    st.error("⚠️ Autoencoder model not found. Please train models first via `python train_all.py`.")
    st.stop()

preprocessor = NetworkDataPreprocessor.load()
autoencoder = AutoencoderAnomalyDetector.load()

# Load benchmark dataset
sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
if sample_file.exists():
    df_raw = pd.read_csv(sample_file)
else:
    from src.data_loader import generate_synthetic_cicids2017
    df_raw = generate_synthetic_cicids2017(n_samples=2000)

X_scaled = preprocessor.transform_dataframe(df_raw)
y_labels = df_raw.get("Label", pd.Series(["BENIGN"] * len(df_raw))).values

# Compute reconstruction errors
recon_errors = autoencoder.get_reconstruction_error(X_scaled)
benign_mask = (y_labels == "BENIGN")
benign_errors = recon_errors[benign_mask]
anomaly_errors = recon_errors[~benign_mask]

# Sidebar / Threshold calibration controls
col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 2])
with col_ctrl1:
    default_thresh = float(autoencoder.threshold)
    custom_threshold = st.slider(
        "Autoencoder Anomaly Threshold (τ)",
        min_value=float(np.min(recon_errors)),
        max_value=float(np.percentile(recon_errors, 99.5)),
        value=default_thresh,
        step=0.005,
        format="%.4f"
    )
with col_ctrl2:
    st.metric("Calibrated Base Threshold", f"{default_thresh:.4f}")
with col_ctrl3:
    is_anomaly_custom = recon_errors > custom_threshold
    detected_anomalies_count = int(np.sum(is_anomaly_custom))
    st.metric("Flagged Zero-Day Flows", f"{detected_anomalies_count:,} / {len(df_raw):,}")

st.markdown("<br>", unsafe_allow_html=True)

# 1. Histogram Distribution
st.markdown("### 📊 Reconstruction Error (MSE) Separation")
fig_hist = plot_reconstruction_error_distribution(benign_errors, anomaly_errors, custom_threshold)
st.plotly_chart(fig_hist, use_container_width=True)

# 2. Latent Bottleneck Projection & Sample Inspector
c1, c2 = st.columns([3, 2])

with c1:
    st.markdown("### 🌐 Latent Space Embedding (Autoencoder Bottleneck)")
    # Extract latent representations
    sample_sub = min(600, len(X_scaled))
    X_sub = X_scaled[:sample_sub]
    y_sub = y_labels[:sample_sub]
    err_sub = recon_errors[:sample_sub]
    
    latent_sub = autoencoder.get_latent_representations(X_sub)
    if latent_sub.shape[1] > 2:
        pca = PCA(n_components=2, random_state=42)
        latent_2d = pca.fit_transform(latent_sub)
    else:
        latent_2d = latent_sub
        
    df_latent = pd.DataFrame({
        "Latent Dimension 1": latent_2d[:, 0],
        "Latent Dimension 2": latent_2d[:, 1],
        "Traffic Class": y_sub,
        "Recon Error": np.round(err_sub, 4),
        "Is Zero-Day Candidate": ["🚨 Anomaly" if e > custom_threshold else "Normal" for e in err_sub]
    })
    
    fig_latent = px.scatter(
        df_latent,
        x="Latent Dimension 1",
        y="Latent Dimension 2",
        color="Traffic Class",
        symbol="Is Zero-Day Candidate",
        hover_data=["Recon Error"],
        title="2D Latent Representation & Clustering",
        color_discrete_map={
            "BENIGN": "#10B981",
            "DDoS": "#EF4444",
            "PortScan": "#3B82F6",
            "Brute Force": "#F59E0B",
            "Web Attack": "#EC4899",
            "Botnet": "#8B5CF6",
            "Infiltration": "#DC2626"
        }
    )
    fig_latent.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        font=dict(color="#E5E7EB"),
        xaxis=dict(gridcolor="#374151"),
        yaxis=dict(gridcolor="#374151"),
        height=400
    )
    st.plotly_chart(fig_latent, use_container_width=True)

with c2:
    st.markdown("### 💡 Why Autoencoders Solve Zero-Day Threats")
    st.markdown("""
    <div class="soc-card">
        <h4 style="color: #06B6D4; margin-top:0;">The Reconstruction Loss Principle</h4>
        <p style="font-size: 0.88rem; line-height: 1.5; color: #D1D5DB;">
        Traditional signature IDS looks for known strings. If an attacker invents a brand-new zero-day payload, signatures miss it.
        </p>
        <p style="font-size: 0.88rem; line-height: 1.5; color: #D1D5DB;">
        ANSA's <strong>Deep Autoencoder</strong> is trained <em>only</em> on clean benign baseline network traffic.
        When a zero-day flow enters the network, the autoencoder fails to reconstruct its novel flow structure, resulting in a <strong>massive reconstruction spike (MSE > τ)</strong>.
        </p>
        <div style="background: rgba(16, 185, 129, 0.15); border-left: 3px solid #10B981; padding: 0.6rem; margin-top: 0.5rem; font-size: 0.82rem;">
            ✅ <strong>Result:</strong> Catches polymorphic malware and novel zero-day exploits without requiring prior signatures.
        </div>
    </div>
    """, unsafe_allow_html=True)
