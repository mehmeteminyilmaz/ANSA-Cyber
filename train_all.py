"""
ANSA Complete Training & Pre-caching Pipeline.
Executes data preprocessing, trains Supervised (XGBoost, Random Forest, PyTorch MLP),
trains Unsupervised Autoencoder on Benign data, generates Adversarial defenses,
and caches performance benchmarks for the Streamlit SOC dashboard.
"""
import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Force UTF-8 on Windows terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Ensure ANSA root is on sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    FEATURES,
    ATTACK_CLASSES,
    MODELS_DIR,
    SAMPLES_DATA_DIR,
    PROCESSED_DATA_DIR,
    SEED
)
from src.data_loader import generate_synthetic_cicids2017
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import XGBoostClassifierWrapper, RandomForestWrapper, PyTorchMLPWrapper
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.adversarial import AdversarialEngine
from src.ensemble import HybridDecisionEngine
from src.utils import evaluate_classifier_performance, benchmark_inference_latency

def main():
    print("=" * 70)
    print("[*] ANSA: Training & Model Calibration Pipeline Starting...")
    print("=" * 70)
    
    # 1. Generate / Load Synthetic Benchmark Dataset
    print("\n[Step 1/6] Ingesting Network Flow Traffic (CICIDS2017 Schema)...")
    dataset_path = SAMPLES_DATA_DIR / "cicids2017_benchmark.csv"
    if not dataset_path.exists():
        df = generate_synthetic_cicids2017(n_samples=10000, benign_ratio=0.60, random_state=SEED)
        df.to_csv(dataset_path, index=False)
        print(f"Generated and cached {len(df):,} network flows -> {dataset_path}")
    else:
        df = pd.read_csv(dataset_path)
        print(f"Loaded {len(df):,} cached network flows from {dataset_path}")
        
    print(f"Attack Distribution:\n{df['Label'].value_counts().to_string()}")

    # 2. Data Preprocessing & Scaling
    print("\n[Step 2/6] Running Data Engineering & SMOTE Pipeline...")
    preprocessor = NetworkDataPreprocessor(use_smote=True)
    X_train_scaled, X_test_scaled, y_train, y_test = preprocessor.fit_transform(df, label_col="Label", test_size=0.2)
    preprocessor.save()
    print(f"Fitted RobustScaler & Preprocessor -> Saved to {MODELS_DIR / 'preprocessor.joblib'}")
    print(f"Train samples: {X_train_scaled.shape[0]} | Test samples: {X_test_scaled.shape[0]}")

    # Extract Benign training samples for Autoencoder
    benign_idx = preprocessor.label_encoder.transform(["BENIGN"])[0]
    X_benign_train = X_train_scaled[y_train == benign_idx]
    
    # 3. Supervised Model Training
    print("\n[Step 3/6] Training Supervised Models (XGBoost, Random Forest, MLP)...")
    
    # A. XGBoost
    print("  -> Training XGBoost Classifier...")
    t0 = time.time()
    xgb = XGBoostClassifierWrapper(n_estimators=80, max_depth=5)
    xgb.fit(X_train_scaled, y_train)
    xgb.save()
    print(f"     XGBoost trained in {time.time()-t0:.2f}s -> Saved to {MODELS_DIR / 'xgboost_model.joblib'}")

    # B. Random Forest
    print("  -> Training Random Forest Classifier...")
    t0 = time.time()
    rf = RandomForestWrapper(n_estimators=60, max_depth=10)
    rf.fit(X_train_scaled, y_train)
    rf.save()
    print(f"     Random Forest trained in {time.time()-t0:.2f}s -> Saved to {MODELS_DIR / 'random_forest.joblib'}")

    # C. MLP
    print("  -> Training MLP Classifier...")
    t0 = time.time()
    mlp = PyTorchMLPWrapper(
        input_dim=X_train_scaled.shape[1],
        num_classes=len(ATTACK_CLASSES),
        hidden_dims=[128, 64, 32],
        epochs=10,
        lr=0.001
    )
    mlp.fit(X_train_scaled, y_train)
    mlp.save()
    print(f"     MLP trained in {time.time()-t0:.2f}s -> Saved")

    # 4. Unsupervised Autoencoder Training (Zero-Day Anomaly Detector)
    print("\n[Step 4/6] Training Unsupervised Autoencoder on BENIGN Traffic...")
    t0 = time.time()
    autoencoder = AutoencoderAnomalyDetector(
        input_dim=X_train_scaled.shape[1],
        latent_dim=8,
        hidden_dims=[64, 32, 16],
        epochs=15,
        percentile_threshold=95.0
    )
    autoencoder.fit(X_benign_train)
    autoencoder.save()
    print(f"     Autoencoder trained in {time.time()-t0:.2f}s | Calibrated Anomaly Threshold: {autoencoder.threshold:.4f}")

    # 5. Adversarial Machine Learning & Robustness Hardening
    print("\n[Step 5/6] Simulating Adversarial Attacks (FGSM & PGD) & Training Robust Model...")
    adv_engine = AdversarialEngine(mlp)
    robustness_baseline = adv_engine.evaluate_robustness(X_test_scaled[:200], y_test[:200], epsilons=[0.01, 0.05, 0.10, 0.20])
    print(f"     Clean Model Accuracy: {robustness_baseline['clean_accuracy']*100:.2f}%")
    print(f"     FGSM Accuracy (eps=0.10): {robustness_baseline['fgsm_accuracies'][2]*100:.2f}% (ASR: {robustness_baseline['fgsm_asr'][2]*100:.2f}%)")
    
    print("  -> Hardening model via Adversarial Training...")
    robust_mlp = adv_engine.train_adversarially_robust_model(X_train_scaled[:1000], y_train[:1000], epochs=5, epsilon=0.10)
    adv_engine_robust = AdversarialEngine(robust_mlp)
    robustness_hardened = adv_engine_robust.evaluate_robustness(X_test_scaled[:200], y_test[:200], epsilons=[0.01, 0.05, 0.10, 0.20])
    print(f"     Hardened Model FGSM Accuracy (eps=0.10): {robustness_hardened['fgsm_accuracies'][2]*100:.2f}% (ASR: {robustness_hardened['fgsm_asr'][2]*100:.2f}%)")

    # 6. Hybrid Ensemble Evaluation & Caching
    print("\n[Step 6/6] Evaluating Hybrid Ensemble & Caching Benchmarks...")
    ensemble = HybridDecisionEngine(xgb_model=xgb, rf_model=rf, mlp_model=mlp, autoencoder=autoencoder)
    ensemble.save()
    
    # Benchmarks
    xgb_preds = xgb.predict(X_test_scaled)
    xgb_probs = xgb.predict_proba(X_test_scaled)
    xgb_perf = evaluate_classifier_performance(y_test, xgb_preds, xgb_probs, ATTACK_CLASSES)
    xgb_lat = benchmark_inference_latency(xgb, X_test_scaled)
    
    rf_preds = rf.predict(X_test_scaled)
    rf_probs = rf.predict_proba(X_test_scaled)
    rf_perf = evaluate_classifier_performance(y_test, rf_preds, rf_probs, ATTACK_CLASSES)
    rf_lat = benchmark_inference_latency(rf, X_test_scaled)
    
    mlp_preds = mlp.predict(X_test_scaled)
    mlp_probs = mlp.predict_proba(X_test_scaled)
    mlp_perf = evaluate_classifier_performance(y_test, mlp_preds, mlp_probs, ATTACK_CLASSES)
    mlp_lat = benchmark_inference_latency(mlp, X_test_scaled)
    
    # Autoencoder evaluation
    is_ae_anomaly, ae_errors = autoencoder.predict_anomaly(X_test_scaled)
    is_actual_attack = (y_test != benign_idx)
    ae_accuracy = float(np.mean(is_ae_anomaly == is_actual_attack))
    
    benchmark_cache = {
        "xgb": {"perf": xgb_perf, "latency": xgb_lat},
        "rf": {"perf": rf_perf, "latency": rf_lat},
        "mlp": {"perf": mlp_perf, "latency": mlp_lat},
        "autoencoder": {
            "threshold": autoencoder.threshold,
            "anomaly_acc": round(ae_accuracy, 4),
            "val_errors_sample": ae_errors[:500].tolist()
        },
        "adversarial": {
            "baseline": robustness_baseline,
            "hardened": robustness_hardened
        },
        "test_sample_size": len(X_test_scaled)
    }
    
    joblib.dump(benchmark_cache, MODELS_DIR / "benchmark_cache.joblib")
    print(f"All benchmarks successfully compiled and saved -> {MODELS_DIR / 'benchmark_cache.joblib'}")
    print("\n[+] ANSA System Pipeline Successfully Initialized and Ready!")
    print("=" * 70)

if __name__ == "__main__":
    main()
