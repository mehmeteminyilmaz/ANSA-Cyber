import os
import joblib
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from src.models.supervised import XGBoostClassifierWrapper, RandomForestWrapper, PyTorchMLPWrapper
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.config import ATTACK_CLASSES, ZERO_DAY_LABEL, MODELS_DIR

class HybridDecisionEngine:
    """
    ANSA Hybrid Hierarchical Ensemble Decision Engine.
    Combines Supervised Multi-Class Classifiers (XGBoost, Random Forest, PyTorch) with
    Unsupervised Deep Autoencoder for robust zero-day and signature-based threat detection.
    """
    def __init__(
        self,
        xgb_model: Optional[XGBoostClassifierWrapper] = None,
        rf_model: Optional[RandomForestWrapper] = None,
        mlp_model: Optional[PyTorchMLPWrapper] = None,
        autoencoder: Optional[AutoencoderAnomalyDetector] = None,
        supervised_weights: Tuple[float, float, float] = (0.45, 0.35, 0.20),
        anomaly_weight: float = 0.30
    ):
        self.xgb = xgb_model
        self.rf = rf_model
        self.mlp = mlp_model
        self.autoencoder = autoencoder
        self.weights = supervised_weights
        self.anomaly_weight = anomaly_weight
        self.classes = list(ATTACK_CLASSES)

    def analyze_flow(
        self,
        X_scaled: np.ndarray,
        custom_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Analyzes batch or single packet flows through the hierarchical decision pipeline.
        
        Returns structured telemetry per flow:
        - final_label: 'BENIGN', specific attack name, or 'Zero-Day (Anomaly)'
        - risk_score: 0.0 - 100.0
        - is_zero_day: bool
        - reconstruction_error: float
        - supervised_probabilities: dict
        - severity: 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
        """
        n_samples = len(X_scaled)
        
        # 1. Supervised Predictions
        xgb_probs = self.xgb.predict_proba(X_scaled) if self.xgb else np.zeros((n_samples, len(self.classes)))
        rf_probs = self.rf.predict_proba(X_scaled) if self.rf else np.zeros((n_samples, len(self.classes)))
        mlp_probs = self.mlp.predict_proba(X_scaled) if self.mlp else np.zeros((n_samples, len(self.classes)))
        
        # Weighted Ensemble Probability
        w_xgb, w_rf, w_mlp = self.weights
        total_w = (w_xgb if self.xgb else 0) + (w_rf if self.rf else 0) + (w_mlp if self.mlp else 0)
        total_w = max(total_w, 1e-6)
        
        ensemble_probs = (w_xgb * xgb_probs + w_rf * rf_probs + w_mlp * mlp_probs) / total_w
        
        # 2. Unsupervised Anomaly Detection
        if self.autoencoder:
            is_anomaly, errors = self.autoencoder.predict_anomaly(X_scaled, custom_threshold=custom_threshold)
            threshold = custom_threshold or self.autoencoder.threshold
        else:
            is_anomaly = np.zeros(n_samples, dtype=bool)
            errors = np.zeros(n_samples, dtype=float)
            threshold = 1.0

        results = []
        for i in range(n_samples):
            prob_dist = ensemble_probs[i]
            top_class_idx = int(np.argmax(prob_dist))
            top_class_name = self.classes[top_class_idx]
            top_prob = float(prob_dist[top_class_idx])
            
            recon_err = float(errors[i])
            anomaly_flag = bool(is_anomaly[i])
            
            # Hierarchical Decision Matrix:
            # Case 1: Supervised says Benign, but Autoencoder detects significant out-of-distribution reconstruction error
            if top_class_name == "BENIGN" and anomaly_flag:
                final_label = ZERO_DAY_LABEL
                is_zero_day = True
                # Scale risk based on how much error exceeds threshold
                error_ratio = min(3.0, recon_err / max(1e-5, threshold))
                risk_score = float(min(100.0, 70.0 + (error_ratio - 1.0) * 15.0))
                severity = "CRITICAL" if risk_score > 85 else "HIGH"
                
            # Case 2: Supervised detected known attack
            elif top_class_name != "BENIGN":
                final_label = top_class_name
                is_zero_day = False
                base_risk = top_prob * 100.0
                # Autoencoder confirms anomaly
                if anomaly_flag:
                    base_risk = min(100.0, base_risk + 5.0)
                risk_score = float(base_risk)
                if top_class_name in ["DDoS", "Infiltration"]:
                    severity = "CRITICAL" if risk_score > 75 else "HIGH"
                else:
                    severity = "HIGH" if risk_score > 70 else ("MEDIUM" if risk_score > 40 else "LOW")
                    
            # Case 3: Benign & Low reconstruction error
            else:
                final_label = "BENIGN"
                is_zero_day = False
                risk_score = float(max(0.0, (1.0 - top_prob) * 40.0 + (recon_err / max(1e-5, threshold)) * 10.0))
                severity = "LOW"
                
            prob_dict = {self.classes[c]: float(prob_dist[c]) for c in range(len(self.classes))}
            
            results.append({
                "final_label": final_label,
                "is_zero_day": is_zero_day,
                "risk_score": round(risk_score, 2),
                "severity": severity,
                "confidence": round(top_prob if final_label != ZERO_DAY_LABEL else (recon_err / max(1e-5, threshold) * 0.5), 4),
                "reconstruction_error": round(recon_err, 6),
                "threshold": round(threshold, 6),
                "probabilities": prob_dict
            })
            
        return results

    def save(self, filepath: Optional[str] = None):
        path = filepath or str(MODELS_DIR / "ensemble_meta.joblib")
        metadata = {
            "weights": self.weights,
            "anomaly_weight": self.anomaly_weight,
            "classes": self.classes
        }
        joblib.dump(metadata, path)

    @classmethod
    def load_full_pipeline(cls) -> "HybridDecisionEngine":
        """Loads all component models and initialises the decision engine."""
        xgb = XGBoostClassifierWrapper.load() if (MODELS_DIR / "xgboost_model.joblib").exists() else None
        rf = RandomForestWrapper.load() if (MODELS_DIR / "random_forest.joblib").exists() else None
        mlp = PyTorchMLPWrapper.load() if (MODELS_DIR / "pytorch_mlp.pt").exists() else None
        ae = AutoencoderAnomalyDetector.load() if (MODELS_DIR / "autoencoder.pt").exists() else None
        
        return cls(xgb_model=xgb, rf_model=rf, mlp_model=mlp, autoencoder=ae)
