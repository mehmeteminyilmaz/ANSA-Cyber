import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DATA_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure essential directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLES_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Random Seed for reproducibility
SEED = 42

# 30 Core High-Value Features inspired by CICIDS2017 standard flow analysis
FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Fwd PSH Flags",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd"
]

# Attack Classes
ATTACK_CLASSES = [
    "BENIGN",
    "DDoS",
    "PortScan",
    "Botnet",
    "Brute Force",
    "Web Attack",
    "Infiltration"
]

# Zero-day anomaly label
ZERO_DAY_LABEL = "Zero-Day (Anomaly)"

# Default Model Training Hyperparameters
SUPERVISED_PARAMS = {
    "xgb": {
        "n_estimators": 120,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": SEED
    },
    "rf": {
        "n_estimators": 100,
        "max_depth": 15,
        "random_state": SEED,
        "n_jobs": -1
    },
    "mlp": {
        "hidden_dims": [128, 64, 32],
        "learning_rate": 0.001,
        "batch_size": 128,
        "epochs": 20
    }
}

AUTOENCODER_PARAMS = {
    "latent_dim": 8,
    "hidden_dims": [64, 32, 16],
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 25,
    "anomaly_percentile_threshold": 95.0
}

ADVERSARIAL_PARAMS = {
    "epsilons": [0.01, 0.05, 0.10, 0.20, 0.30],
    "pgd_steps": 10,
    "pgd_alpha": 0.02
}
