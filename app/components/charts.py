import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from typing import List, Dict, Any, Optional

def plot_threat_distribution(attack_counts: Dict[str, int]) -> go.Figure:
    """Pie chart showing distribution of detected attacks vs benign traffic."""
    labels = list(attack_counts.keys())
    values = list(attack_counts.values())
    
    colors = [
        "#10B981" if l == "BENIGN" else
        "#EF4444" if "DDoS" in l or "Infiltration" in l else
        "#F59E0B" if "Zero-Day" in l else
        "#06B6D4" for l in labels
    ]
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#1F2937", width=2)),
        textinfo="label+percent"
    )])
    
    fig.update_layout(
        title="Detected Traffic Threat Composition",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        margin=dict(l=10, r=10, t=40, b=10),
        height=320,
        showlegend=False
    )
    return fig

def plot_reconstruction_error_distribution(
    benign_errors: np.ndarray,
    anomaly_errors: np.ndarray,
    threshold: float
) -> go.Figure:
    """Histogram showing Autoencoder reconstruction error separation between normal and zero-day flows."""
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=benign_errors,
        name="Normal / Benign Traffic",
        marker_color="#10B981",
        opacity=0.65,
        nbinsx=40
    ))
    
    fig.add_trace(go.Histogram(
        x=anomaly_errors,
        name="Zero-Day / Outliers",
        marker_color="#EF4444",
        opacity=0.75,
        nbinsx=40
    ))
    
    # Add vertical line for threshold
    fig.add_vline(
        x=threshold,
        line_width=3,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Anomaly Threshold ({threshold:.4f})",
        annotation_position="top right",
        annotation_font_color="#F59E0B"
    )
    
    fig.update_layout(
        barmode="overlay",
        title="Autoencoder Reconstruction MSE Loss Distribution",
        xaxis_title="Reconstruction Error (MSE)",
        yaxis_title="Packet Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        font=dict(color="#E5E7EB"),
        xaxis=dict(gridcolor="#374151"),
        yaxis=dict(gridcolor="#374151"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=350
    )
    return fig

def plot_adversarial_robustness_curve(
    epsilons: List[float],
    baseline_acc: List[float],
    hardened_acc: List[float],
    attack_type: str = "FGSM"
) -> go.Figure:
    """Line chart comparing standard vs adversarially hardened model accuracy under attack."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epsilons,
        y=[a * 100 for a in baseline_acc],
        mode="lines+markers",
        name=f"Standard Model ({attack_type})",
        line=dict(color="#EF4444", width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=epsilons,
        y=[a * 100 for a in hardened_acc],
        mode="lines+markers",
        name=f"Adversarially Hardened Model ({attack_type})",
        line=dict(color="#10B981", width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title=f"Defense Robustness against {attack_type} Perturbation Budget (ε)",
        xaxis_title="Perturbation Budget (ε)",
        yaxis_title="Model Accuracy (%)",
        yaxis=dict(range=[0, 105], gridcolor="#374151"),
        xaxis=dict(gridcolor="#374151"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        font=dict(color="#E5E7EB"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=350
    )
    return fig
