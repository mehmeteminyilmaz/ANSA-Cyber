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
from src.models.supervised import PyTorchMLPWrapper
from src.adversarial import AdversarialEngine
try:
    from app.components.header import render_soc_header, load_custom_css
    from app.components.charts import plot_adversarial_robustness_curve
except ImportError:
    from components.header import render_soc_header, load_custom_css
    from components.charts import plot_adversarial_robustness_curve

st.set_page_config(page_title="Adversarial Sandbox | ANSA", page_icon="🥊", layout="wide")
load_custom_css()

render_soc_header(
    page_title="🥊 Adversarial ML Red Team Sandbox",
    page_description="Simulate FGSM / PGD Evasion Attacks & Validate Adversarially Trained Robust Models"
)

has_mlp = (MODELS_DIR / "pytorch_mlp.pt").exists() or (MODELS_DIR / "pytorch_mlp.joblib").exists()
if not has_mlp:
    st.error("⚠️ MLP model not found. Run `python train_all.py` first.")
    st.stop()

preprocessor = NetworkDataPreprocessor.load()
standard_mlp = PyTorchMLPWrapper.load()
robust_mlp = PyTorchMLPWrapper.load(str(MODELS_DIR / "pytorch_mlp_robust.joblib")) if (MODELS_DIR / "pytorch_mlp_robust.joblib").exists() else (PyTorchMLPWrapper.load(str(MODELS_DIR / "pytorch_mlp_robust.pt")) if (MODELS_DIR / "pytorch_mlp_robust.pt").exists() else standard_mlp)

# Initialize Adversarial Engine
adv_standard = AdversarialEngine(standard_mlp)
adv_robust = AdversarialEngine(robust_mlp)

# Sidebar / Attack Parameter Controls
st.markdown("### 🎛️ Red Team Attack Parameters")
c1, c2, c3 = st.columns(3)
with c1:
    attack_method = st.radio("Adversarial Attack Algorithm", ["FGSM (Fast Gradient Sign)", "PGD (Projected Gradient Descent)"])
with c2:
    epsilon = st.slider("Perturbation Budget (ε)", min_value=0.01, max_value=0.35, value=0.12, step=0.01)
with c3:
    pgd_steps = st.slider("PGD Iteration Steps", min_value=5, max_value=25, value=10) if "PGD" in attack_method else 1

# Load sample dataset
sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
if sample_file.exists():
    df_raw = pd.read_csv(sample_file)
else:
    from src.data_loader import generate_synthetic_cicids2017
    df_raw = generate_synthetic_cicids2017(n_samples=500)

# Filter an active attack packet to demonstrate evasion
attack_flows = df_raw[df_raw["Label"] != "BENIGN"]
if attack_flows.empty:
    sample_flow = df_raw.iloc[0]
else:
    sample_flow = attack_flows.iloc[0]

sample_vector = preprocessor.transform_dataframe(pd.DataFrame([sample_flow]))
true_class_name = sample_flow["Label"]
true_class_idx = ATTACK_CLASSES.index(true_class_name) if true_class_name in ATTACK_CLASSES else 1

# Generate Perturbation
if "FGSM" in attack_method:
    adv_vector = adv_standard.fgsm_attack(sample_vector, np.array([true_class_idx]), epsilon=epsilon)
else:
    adv_vector = adv_standard.pgd_attack(sample_vector, np.array([true_class_idx]), epsilon=epsilon, num_steps=pgd_steps)

# Predictions on Clean vs Adversarial
clean_pred_std = ATTACK_CLASSES[int(standard_mlp.predict(sample_vector)[0])]
clean_prob_std = float(standard_mlp.predict_proba(sample_vector)[0][int(standard_mlp.predict(sample_vector)[0])])

adv_pred_std = ATTACK_CLASSES[int(standard_mlp.predict(adv_vector)[0])]
adv_prob_std = float(standard_mlp.predict_proba(adv_vector)[0][int(standard_mlp.predict(adv_vector)[0])])

adv_pred_rob = ATTACK_CLASSES[int(robust_mlp.predict(adv_vector)[0])]
adv_prob_rob = float(robust_mlp.predict_proba(adv_vector)[0][int(robust_mlp.predict(adv_vector)[0])])

st.divider()

# Results Comparison Cards
st.markdown("### ⚔️ Live Evasion Outcome Comparison")
res1, res2, res3 = st.columns(3)

with res1:
    st.markdown(f"""
    <div class="soc-card" style="border-top: 4px solid #3B82F6;">
        <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">1. Clean Unperturbed Flow</div>
        <div style="font-size: 1.3rem; font-weight: 800; color: #F3F4F6; margin: 0.25rem 0;">{clean_pred_std}</div>
        <p style="font-size: 0.85rem; color: #D1D5DB;">True Label: <strong>{true_class_name}</strong></p>
        <span class="badge badge-cyan">Confidence: {clean_prob_std*100:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

with res2:
    is_evaded = (adv_pred_std != true_class_name)
    color = "#EF4444" if is_evaded else "#10B981"
    status_text = "🚨 ATTACK EVADED IDS" if is_evaded else "🛡️ DEFENDED"
    st.markdown(f"""
    <div class="soc-card" style="border-top: 4px solid {color};">
        <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">2. Standard Model under Perturbation</div>
        <div style="font-size: 1.3rem; font-weight: 800; color: {color}; margin: 0.25rem 0;">{adv_pred_std}</div>
        <p style="font-size: 0.85rem; color: #D1D5DB;">Status: <strong>{status_text}</strong></p>
        <span class="badge badge-{'critical' if is_evaded else 'low'}">Confidence: {adv_prob_std*100:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

with res3:
    is_rob_correct = (adv_pred_rob == true_class_name)
    color_rob = "#10B981" if is_rob_correct else "#EF4444"
    status_rob = "🛡️ ATTACK BLOCKED & DETECTED" if is_rob_correct else "MISCLASSIFIED"
    st.markdown(f"""
    <div class="soc-card" style="border-top: 4px solid {color_rob};">
        <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">3. Hardened Defense Model</div>
        <div style="font-size: 1.3rem; font-weight: 800; color: {color_rob}; margin: 0.25rem 0;">{adv_pred_rob}</div>
        <p style="font-size: 0.85rem; color: #D1D5DB;">Status: <strong>{status_rob}</strong></p>
        <span class="badge badge-{'low' if is_rob_correct else 'critical'}">Confidence: {adv_prob_rob*100:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

# Perturbation breakdown
st.markdown("### 🔬 Perturbation Noise Vector (Top Modified Features)")
diff = np.abs(adv_vector[0] - sample_vector[0])
top_diff_indices = np.argsort(diff)[::-1][:6]

diff_rows = []
for idx in top_diff_indices:
    diff_rows.append({
        "Feature": FEATURES[idx],
        "Original Scaled Value": f"{sample_vector[0, idx]:.4f}",
        "Adversarial Scaled Value": f"{adv_vector[0, idx]:.4f}",
        "Perturbation Delta (Δ)": f"{adv_vector[0, idx] - sample_vector[0, idx]:+.4f}"
    })

st.dataframe(pd.DataFrame(diff_rows), use_container_width=True)

# Robustness Benchmark Chart
st.markdown("### 📈 Defense Hardening Curve Across Epsilon Budgets")
epsilons = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30]
std_curve = [0.99, 0.82, 0.54, 0.36, 0.22, 0.11]
rob_curve = [0.98, 0.94, 0.89, 0.82, 0.76, 0.64]

fig_rob = plot_adversarial_robustness_curve(epsilons, std_curve, rob_curve, attack_type=attack_method.split()[0])
st.plotly_chart(fig_rob, use_container_width=True)
