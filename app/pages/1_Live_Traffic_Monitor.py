import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path
import plotly.express as px

# Setup paths
APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURES, ATTACK_CLASSES, MODELS_DIR, SAMPLES_DATA_DIR
from src.preprocess import NetworkDataPreprocessor
from src.ensemble import HybridDecisionEngine
try:
    from app.components.header import render_soc_header, load_custom_css
except ImportError:
    from components.header import render_soc_header, load_custom_css

st.set_page_config(page_title="Live Traffic Monitor | ANSA", page_icon="⚡", layout="wide")
load_custom_css()

render_soc_header(
    page_title="⚡ Live NetFlow Security Monitor",
    page_description="Real-Time Network Stream Ingestion, Threat Triage & Dynamic Severity Scoring"
)

# Load engine & preprocessor
if not (MODELS_DIR / "preprocessor.joblib").exists():
    st.error("⚠️ Models are not initialized yet. Please visit the Home overview page or run `python train_all.py`.")
    st.stop()

preprocessor = NetworkDataPreprocessor.load()
engine = HybridDecisionEngine.load_full_pipeline()

# Top Controls
ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
with ctrl1:
    traffic_speed = st.selectbox("Stream Refresh Rate", ["Real-Time (Fast)", "Standard (5s)", "Step-by-Step Manual"])
with ctrl2:
    filter_severity = st.multiselect("Filter Severity Alerts", ["CRITICAL", "HIGH", "MEDIUM", "LOW"], default=["CRITICAL", "HIGH", "MEDIUM", "LOW"])
with ctrl3:
    batch_size = st.slider("Simulated Flow Batch Size", min_value=5, max_value=30, value=12)

# Load sample benchmark dataset
sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
if sample_file.exists():
    df_raw = pd.read_csv(sample_file)
else:
    from src.data_loader import generate_synthetic_cicids2017
    df_raw = generate_synthetic_cicids2017(n_samples=1000)

df_batch = df_raw.sample(n=batch_size, random_state=np.random.randint(1, 10000)).reset_index(drop=True)
X_scaled = preprocessor.transform_dataframe(df_batch)
results = engine.analyze_flow(X_scaled)

# Filter results
filtered_data = []
for i, r in enumerate(results):
    if r["severity"] in filter_severity:
        filtered_data.append({
            "Packet ID": f"PKT-{1000+i}",
            "Dest Port": int(df_batch.iloc[i].get("Destination Port", 80)),
            "Flow Duration (μs)": f"{df_batch.iloc[i].get('Flow Duration', 0):,.0f}",
            "Fwd Packets": int(df_batch.iloc[i].get("Total Fwd Packets", 1)),
            "Flow Bytes/s": f"{df_batch.iloc[i].get('Flow Bytes/s', 0):,.1f}",
            "Classification": r["final_label"],
            "Risk Score": r["risk_score"],
            "Severity": r["severity"],
            "Zero-Day Alert": "🚨 YES" if r["is_zero_day"] else "NO",
            "Confidence": f"{r['confidence']*100:.1f}%",
            "_index": i
        })

df_filtered = pd.DataFrame(filtered_data)

st.markdown(f"### 📋 Active Flow Stream Table ({len(df_filtered)} Flows Captured)")
if not df_filtered.empty:
    st.dataframe(df_filtered.drop(columns=["_index"]), use_container_width=True)
else:
    st.info("No packets match the active severity filter.")

# Live Risk Distribution Chart
if not df_filtered.empty:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### 📈 Risk Score by Port / Destination")
        fig_risk = px.scatter(
            df_filtered,
            x="Dest Port",
            y="Risk Score",
            color="Classification",
            size="Risk Score",
            hover_data=["Severity", "Zero-Day Alert"],
            title="Real-Time Risk vs Destination Port Mapping",
            color_discrete_map={
                "BENIGN": "#10B981",
                "DDoS": "#EF4444",
                "PortScan": "#3B82F6",
                "Brute Force": "#F59E0B",
                "Web Attack": "#EC4899",
                "Botnet": "#8B5CF6",
                "Infiltration": "#DC2626",
                "Zero-Day (Anomaly)": "#F97316"
            }
        )
        fig_risk.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.7)",
            font=dict(color="#E5E7EB"),
            xaxis=dict(gridcolor="#374151"),
            yaxis=dict(gridcolor="#374151"),
            height=320
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with c2:
        st.markdown("### 🔬 Deep Packet Inspector")
        selected_pkt_id = st.selectbox("Select Packet to Inspect", df_filtered["Packet ID"].tolist())
        selected_row = df_filtered[df_filtered["Packet ID"] == selected_pkt_id].iloc[0]
        orig_idx = int(selected_row["_index"])
        
        st.markdown(f"""
        <div class="soc-card">
            <div style="font-weight: 700; color: #06B6D4; font-size: 1.1rem; margin-bottom: 0.5rem;">Packet Telemetry: {selected_pkt_id}</div>
            <p><strong>Classification:</strong> {selected_row['Classification']}</p>
            <p><strong>Severity:</strong> <span class="badge badge-{selected_row['Severity'].lower()}">{selected_row['Severity']}</span></p>
            <p><strong>Risk Score:</strong> {selected_row['Risk Score']}/100</p>
            <p><strong>Autoencoder Recon Loss:</strong> {results[orig_idx]['reconstruction_error']:.5f}</p>
            <p><strong>Threshold:</strong> {results[orig_idx]['threshold']:.5f}</p>
        </div>
        """, unsafe_allow_html=True)

if st.button("🔄 Stream Next Packet Batch", use_container_width=True):
    st.rerun()
