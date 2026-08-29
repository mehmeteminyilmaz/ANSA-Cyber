import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

from src.config import (
    FEATURES,
    ATTACK_CLASSES,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLES_DATA_DIR,
    SEED
)

def generate_synthetic_cicids2017(
    n_samples: int = 15000,
    benign_ratio: float = 0.65,
    random_state: int = SEED
) -> pd.DataFrame:
    """
    Generates a realistic synthetic network flow dataset mimicking CICIDS2017 statistical properties.
    Useful for out-of-the-box demonstrations, testing, and training without requiring 10GB+ CSV downloads.
    """
    np.random.seed(random_state)
    attack_types = [c for c in ATTACK_CLASSES if c != "BENIGN"]
    n_attacks_per_type = (n_samples - int(n_samples * benign_ratio)) // len(attack_types)
    n_attacks = n_attacks_per_type * len(attack_types)
    n_benign = n_samples - n_attacks
    n_per_attack = n_attacks_per_type
    
    records = []
    
    # 1. BENIGN (Normal Web / HTTPS / Office traffic)
    for _ in range(n_benign):
        dest_port = np.random.choice([80, 443, 8080, 53, 22, 445, 139, 3389], p=[0.25, 0.45, 0.05, 0.15, 0.03, 0.03, 0.02, 0.02])
        flow_duration = float(np.random.exponential(scale=250000) + 50)
        fwd_pkts = int(np.random.poisson(lam=12) + 1)
        bwd_pkts = int(np.random.poisson(lam=15) + 1)
        
        fwd_len_mean = float(np.random.normal(loc=350, scale=120))
        bwd_len_mean = float(np.random.normal(loc=850, scale=300))
        
        records.append({
            "Destination Port": dest_port,
            "Flow Duration": flow_duration,
            "Total Fwd Packets": fwd_pkts,
            "Total Backward Packets": bwd_pkts,
            "Total Length of Fwd Packets": max(1, fwd_pkts * fwd_len_mean),
            "Total Length of Bwd Packets": max(1, bwd_pkts * bwd_len_mean),
            "Fwd Packet Length Max": max(64, fwd_len_mean * 2.2),
            "Fwd Packet Length Min": max(20, fwd_len_mean * 0.2),
            "Fwd Packet Length Mean": max(20, fwd_len_mean),
            "Fwd Packet Length Std": max(5, fwd_len_mean * 0.4),
            "Bwd Packet Length Max": max(64, bwd_len_mean * 1.8),
            "Bwd Packet Length Min": max(20, bwd_len_mean * 0.1),
            "Bwd Packet Length Mean": max(20, bwd_len_mean),
            "Bwd Packet Length Std": max(5, bwd_len_mean * 0.5),
            "Flow Bytes/s": max(100.0, (fwd_pkts * fwd_len_mean + bwd_pkts * bwd_len_mean) / max(0.001, flow_duration / 1e6)),
            "Flow Packets/s": max(1.0, (fwd_pkts + bwd_pkts) / max(0.001, flow_duration / 1e6)),
            "Flow IAT Mean": max(10.0, flow_duration / max(1, (fwd_pkts + bwd_pkts))),
            "Flow IAT Std": max(5.0, flow_duration / max(1, (fwd_pkts + bwd_pkts)) * 0.6),
            "Flow IAT Max": max(20.0, flow_duration * 0.8),
            "Flow IAT Min": max(1.0, np.random.exponential(scale=20)),
            "Fwd IAT Total": flow_duration * 0.9,
            "Fwd IAT Mean": max(10.0, flow_duration / max(1, fwd_pkts)),
            "Fwd IAT Std": max(5.0, flow_duration / max(1, fwd_pkts) * 0.5),
            "Bwd IAT Total": flow_duration * 0.85,
            "Bwd IAT Mean": max(10.0, flow_duration / max(1, bwd_pkts)),
            "Bwd IAT Std": max(5.0, flow_duration / max(1, bwd_pkts) * 0.5),
            "Fwd PSH Flags": int(np.random.rand() > 0.85),
            "FIN Flag Count": int(np.random.rand() > 0.2),
            "SYN Flag Count": int(np.random.rand() > 0.4),
            "RST Flag Count": int(np.random.rand() > 0.95),
            "PSH Flag Count": int(np.random.rand() > 0.5),
            "ACK Flag Count": 1,
            "URG Flag Count": 0,
            "Down/Up Ratio": float(bwd_pkts / max(1, fwd_pkts)),
            "Average Packet Size": float((fwd_pkts * fwd_len_mean + bwd_pkts * bwd_len_mean) / max(1, fwd_pkts + bwd_pkts)),
            "Avg Fwd Segment Size": max(20, fwd_len_mean),
            "Avg Bwd Segment Size": max(20, bwd_len_mean),
            "Init_Win_bytes_forward": int(np.random.choice([8192, 29200, 65535])),
            "Init_Win_bytes_backward": int(np.random.choice([8192, 29200, 65535])),
            "act_data_pkt_fwd": max(1, int(fwd_pkts * 0.7)),
            "Label": "BENIGN"
        })
        
    # 2. Attacks
    for atk in attack_types:
        for _ in range(n_per_attack):
            if atk == "DDoS":
                # High packet rate, short duration or massive volume, SYN floods
                flow_duration = float(np.random.exponential(scale=15000) + 10)
                fwd_pkts = int(np.random.poisson(lam=120) + 50)
                bwd_pkts = int(np.random.poisson(lam=2) + 0)
                fwd_len_mean = float(np.random.normal(loc=64, scale=10))
                bwd_len_mean = float(np.random.normal(loc=40, scale=5)) if bwd_pkts > 0 else 0.0
                dest_port = int(np.random.choice([80, 443, 53, 8080]))
                syn_flag, rst_flag, ack_flag = 1, int(np.random.rand() > 0.5), int(np.random.rand() > 0.8)
            elif atk == "PortScan":
                # Rapid probing across diverse high/low ports, minimal payload, fast IAT
                flow_duration = float(np.random.exponential(scale=5000) + 1)
                fwd_pkts = int(np.random.choice([1, 2, 3]))
                bwd_pkts = int(np.random.choice([0, 1]))
                fwd_len_mean = 44.0
                bwd_len_mean = 40.0 if bwd_pkts > 0 else 0.0
                dest_port = int(np.random.randint(1, 65535))
                syn_flag, rst_flag, ack_flag = 1, int(np.random.rand() > 0.4), int(np.random.rand() > 0.7)
            elif atk == "Brute Force":
                # Targeted auth services (SSH:22, RDP:3389, FTP:21), repetitive short bursts
                flow_duration = float(np.random.exponential(scale=80000) + 500)
                fwd_pkts = int(np.random.poisson(lam=25) + 5)
                bwd_pkts = int(np.random.poisson(lam=20) + 4)
                fwd_len_mean = float(np.random.normal(loc=95, scale=20))
                bwd_len_mean = float(np.random.normal(loc=110, scale=25))
                dest_port = int(np.random.choice([22, 21, 3389, 445]))
                syn_flag, rst_flag, ack_flag = 1, 0, 1
            elif atk == "Web Attack":
                # SQLi / XSS / LFI payloads on port 80/443/8080, large forward request payload
                flow_duration = float(np.random.exponential(scale=180000) + 2000)
                fwd_pkts = int(np.random.poisson(lam=18) + 3)
                bwd_pkts = int(np.random.poisson(lam=12) + 2)
                fwd_len_mean = float(np.random.normal(loc=1250, scale=400)) # large malicious script payload
                bwd_len_mean = float(np.random.normal(loc=450, scale=150))
                dest_port = int(np.random.choice([80, 443, 8080, 8443]))
                syn_flag, rst_flag, ack_flag = 1, 0, 1
            elif atk == "Botnet":
                # Periodic beaconing, C2 channels (IRC/HTTP), regular IAT interval
                flow_duration = float(np.random.exponential(scale=400000) + 50000)
                fwd_pkts = int(np.random.poisson(lam=8) + 2)
                bwd_pkts = int(np.random.poisson(lam=7) + 2)
                fwd_len_mean = float(np.random.normal(loc=150, scale=30))
                bwd_len_mean = float(np.random.normal(loc=200, scale=40))
                dest_port = int(np.random.choice([6667, 8080, 443, 8000, 9001]))
                syn_flag, rst_flag, ack_flag = 1, 0, 1
            else: # Infiltration
                # Low & slow stealth lateral movement, anomaly ports, unusual segment size
                flow_duration = float(np.random.exponential(scale=600000) + 10000)
                fwd_pkts = int(np.random.poisson(lam=14) + 2)
                bwd_pkts = int(np.random.poisson(lam=10) + 1)
                fwd_len_mean = float(np.random.normal(loc=550, scale=180))
                bwd_len_mean = float(np.random.normal(loc=650, scale=200))
                dest_port = int(np.random.choice([135, 139, 445, 88, 389, 5985]))
                syn_flag, rst_flag, ack_flag = 1, int(np.random.rand() > 0.7), 1
                
            records.append({
                "Destination Port": dest_port,
                "Flow Duration": flow_duration,
                "Total Fwd Packets": fwd_pkts,
                "Total Backward Packets": bwd_pkts,
                "Total Length of Fwd Packets": max(1, fwd_pkts * fwd_len_mean),
                "Total Length of Bwd Packets": max(0, bwd_pkts * bwd_len_mean),
                "Fwd Packet Length Max": max(40, fwd_len_mean * 2.0),
                "Fwd Packet Length Min": max(20, fwd_len_mean * 0.3),
                "Fwd Packet Length Mean": max(20, fwd_len_mean),
                "Fwd Packet Length Std": max(2, fwd_len_mean * 0.35),
                "Bwd Packet Length Max": max(0, bwd_len_mean * 1.6),
                "Bwd Packet Length Min": max(0, bwd_len_mean * 0.1),
                "Bwd Packet Length Mean": max(0, bwd_len_mean),
                "Bwd Packet Length Std": max(0, bwd_len_mean * 0.4),
                "Flow Bytes/s": max(10.0, (fwd_pkts * fwd_len_mean + bwd_pkts * bwd_len_mean) / max(0.0001, flow_duration / 1e6)),
                "Flow Packets/s": max(0.1, (fwd_pkts + bwd_pkts) / max(0.0001, flow_duration / 1e6)),
                "Flow IAT Mean": max(1.0, flow_duration / max(1, (fwd_pkts + bwd_pkts))),
                "Flow IAT Std": max(0.5, flow_duration / max(1, (fwd_pkts + bwd_pkts)) * 0.5),
                "Flow IAT Max": max(10.0, flow_duration * 0.7),
                "Flow IAT Min": max(0.1, np.random.exponential(scale=10)),
                "Fwd IAT Total": flow_duration * 0.9,
                "Fwd IAT Mean": max(1.0, flow_duration / max(1, fwd_pkts)),
                "Fwd IAT Std": max(0.5, flow_duration / max(1, fwd_pkts) * 0.4),
                "Bwd IAT Total": flow_duration * 0.8,
                "Bwd IAT Mean": max(1.0, flow_duration / max(1, max(1, bwd_pkts))),
                "Bwd IAT Std": max(0.5, flow_duration / max(1, max(1, bwd_pkts)) * 0.4),
                "Fwd PSH Flags": int(np.random.rand() > 0.8),
                "FIN Flag Count": int(np.random.rand() > 0.4),
                "SYN Flag Count": syn_flag,
                "RST Flag Count": rst_flag,
                "PSH Flag Count": int(np.random.rand() > 0.6),
                "ACK Flag Count": ack_flag,
                "URG Flag Count": int(np.random.rand() > 0.95),
                "Down/Up Ratio": float(bwd_pkts / max(1, fwd_pkts)),
                "Average Packet Size": float((fwd_pkts * fwd_len_mean + bwd_pkts * bwd_len_mean) / max(1, fwd_pkts + bwd_pkts)),
                "Avg Fwd Segment Size": max(20, fwd_len_mean),
                "Avg Bwd Segment Size": max(0, bwd_len_mean),
                "Init_Win_bytes_forward": int(np.random.choice([0, 1024, 8192, 29200, 65535])),
                "Init_Win_bytes_backward": int(np.random.choice([0, 8192, 29200, 65535])),
                "act_data_pkt_fwd": max(0, int(fwd_pkts * 0.6)),
                "Label": atk
            })
            
    df = pd.DataFrame(records)
    # Shuffle dataframe
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df


def load_dataset(file_path: Optional[str] = None) -> pd.DataFrame:
    """
    Loads dataset from raw path or generates/caches synthetic benchmark if path is not specified.
    """
    sample_file = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
    
    if file_path and os.path.exists(file_path):
        df = pd.read_csv(file_path)
    elif sample_file.exists():
        df = pd.read_csv(sample_file)
    else:
        df = generate_synthetic_cicids2017(n_samples=15000)
        df.to_csv(sample_file, index=False)
        
    return df
