import os
import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import plotly.graph_objects as go
from typing import Dict, Any, List, Optional, Tuple

from src.config import FEATURES, ATTACK_CLASSES

class XAIEngine:
    """
    Explainable AI (XAI) Engine utilizing SHAP (Shapley Additive exPlanations)
    and LIME (Local Interpretable Model-agnostic Explanations).
    Enables security analysts to understand WHY a network flow was flagged.
    """
    def __init__(
        self,
        model,
        background_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        model_type: str = "tree" # 'tree' or 'blackbox'
    ):
        self.model = model
        self.background_data = background_data
        self.feature_names = feature_names or list(FEATURES)
        self.class_names = class_names or list(ATTACK_CLASSES)
        self.model_type = model_type
        
        # Initialize SHAP Explainer
        if model_type == "tree":
            # For XGBoost / Random Forest
            actual_model = getattr(model, "model", model)
            self.shap_explainer = shap.TreeExplainer(actual_model)
        else:
            # Fallback KernelExplainer for blackbox / PyTorch
            predict_fn = getattr(model, "predict_proba", model)
            # Use small background sample for performance
            bg_sample = shap.sample(background_data, min(50, len(background_data)))
            self.shap_explainer = shap.KernelExplainer(predict_fn, bg_sample)
            
        # Initialize LIME Explainer
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.background_data,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            random_state=42
        )

    def explain_flow_shap(
        self,
        packet_vector: np.ndarray,
        target_class_idx: Optional[int] = None,
        top_k: int = 8
    ) -> Dict[str, Any]:
        """
        Calculates SHAP values for a single flow sample vector (1, n_features).
        Returns top positive and negative driving features with impact scores.
        """
        if packet_vector.ndim == 1:
            packet_vector = packet_vector.reshape(1, -1)
            
        shap_values = self.shap_explainer.shap_values(packet_vector)
        
        # Handle multi-class vs binary output shapes
        if isinstance(shap_values, list):
            # List of arrays per class
            if target_class_idx is None:
                # Top predicted class
                preds = getattr(self.model, "predict", lambda x: [0])(packet_vector)
                target_class_idx = int(preds[0])
            class_shap = shap_values[target_class_idx][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            # (n_samples, n_features, n_classes)
            if target_class_idx is None:
                preds = getattr(self.model, "predict", lambda x: [0])(packet_vector)
                target_class_idx = int(preds[0])
            class_shap = shap_values[0, :, target_class_idx]
        else:
            class_shap = shap_values[0] if shap_values.ndim > 1 else shap_values

        # Rank features by absolute SHAP attribution
        abs_indices = np.argsort(np.abs(class_shap))[::-1]
        top_indices = abs_indices[:top_k]
        
        explanations = []
        for idx in top_indices:
            explanations.append({
                "feature": self.feature_names[idx],
                "shap_value": float(class_shap[idx]),
                "feature_value": float(packet_vector[0, idx]),
                "impact": "Increases Attack Likelihood" if class_shap[idx] > 0 else "Decreases Risk / Normal"
            })
            
        return {
            "target_class": self.class_names[target_class_idx] if target_class_idx < len(self.class_names) else "Attack",
            "target_class_idx": target_class_idx,
            "top_features": explanations,
            "all_shap_values": class_shap.tolist()
        }

    def explain_flow_lime(
        self,
        packet_vector: np.ndarray,
        predict_fn,
        top_k: int = 8
    ) -> List[Tuple[str, float]]:
        """
        Calculates LIME local surrogate explanations for a single flow sample.
        """
        if packet_vector.ndim == 2:
            vec = packet_vector[0]
        else:
            vec = packet_vector
            
        exp = self.lime_explainer.explain_instance(
            data_row=vec,
            predict_fn=predict_fn,
            num_features=top_k
        )
        return exp.as_list()

    def generate_waterfall_figure(self, shap_explanation: Dict[str, Any]) -> go.Figure:
        """
        Generates an interactive Plotly horizontal bar/waterfall chart showing feature contributions.
        """
        features_data = shap_explanation["top_features"]
        names = [f["feature"] for f in features_data][::-1]
        vals = [f["shap_value"] for f in features_data][::-1]
        colors = ["#EF4444" if v > 0 else "#10B981" for v in vals]
        
        fig = go.Figure(go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#374151", width=1)),
            text=[f"{v:+.3f}" for v in vals],
            textposition="auto"
        ))
        
        fig.update_layout(
            title=f"SHAP Feature Attribution: {shap_explanation['target_class']}",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.7)",
            font=dict(color="#E5E7EB"),
            xaxis=dict(title="SHAP Value (Contribution to Prediction)", gridcolor="#374151"),
            yaxis=dict(title="Flow Feature", gridcolor="#374151"),
            margin=dict(l=20, r=20, t=50, b=20),
            height=380
        )
        return fig
