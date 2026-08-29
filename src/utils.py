import numpy as np
import pandas as pd
import time
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
import plotly.figure_factory as ff
import plotly.graph_objects as go

from src.config import ATTACK_CLASSES

def evaluate_classifier_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes standard multi-class cybersecurity evaluation metrics.
    """
    classes = class_names or list(ATTACK_CLASSES)
    
    # Calculate macro/weighted metrics
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    accuracy = float(np.mean(y_true == y_pred))
    
    cm = confusion_matrix(y_true, y_pred)
    
    # ROC AUC if proba is provided
    auc_score = None
    if y_proba is not None:
        try:
            auc_score = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        except Exception:
            auc_score = None
            
    report = classification_report(y_true, y_pred, target_names=classes[:len(np.unique(y_true))], output_dict=True, zero_division=0)
    
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "roc_auc": round(auc_score, 4) if auc_score is not None else "N/A",
        "confusion_matrix": cm.tolist(),
        "detailed_report": report
    }


def benchmark_inference_latency(model, X_sample: np.ndarray, n_iterations: int = 100) -> Dict[str, float]:
    """
    Measures per-flow inference latency in milliseconds.
    """
    predict_fn = getattr(model, "predict_proba", getattr(model, "predict", None))
    if predict_fn is None:
        return {"avg_latency_ms": 0.0, "throughput_fps": 0.0}
        
    single_packet = X_sample[:1]
    
    # Warmup
    for _ in range(10):
        predict_fn(single_packet)
        
    start_time = time.perf_counter()
    for _ in range(n_iterations):
        predict_fn(single_packet)
    total_time = time.perf_counter() - start_time
    
    avg_latency = (total_time / n_iterations) * 1000.0 # ms
    throughput = (1.0 / (total_time / n_iterations)) if total_time > 0 else 0.0
    
    return {
        "avg_latency_ms": round(avg_latency, 3),
        "throughput_fps": round(throughput, 1)
    }


import plotly.express as px

def plot_confusion_matrix_plotly(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix"
) -> go.Figure:
    """Creates a dark-mode interactive Plotly heatmap for Confusion Matrices."""
    classes = class_names or list(ATTACK_CLASSES)
    cm_arr = np.array(cm)
    dim = min(len(classes), cm_arr.shape[0])
    labels = classes[:dim]
    z = cm_arr[:dim, :dim]
    
    fig = px.imshow(
        z,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Viridis",
        aspect="auto"
    )
    
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        font=dict(color="#E5E7EB"),
        xaxis=dict(title="Predicted Security Class", tickangle=45),
        yaxis=dict(title="Actual Ground Truth"),
        margin=dict(l=30, r=30, t=50, b=30),
        height=450
    )
    return fig
