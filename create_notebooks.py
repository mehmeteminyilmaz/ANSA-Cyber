import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def create_notebook(filename: str, title: str, description: str, cells_data: list):
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {title}\n",
                    f"{description}\n",
                    "\n",
                    "---\n",
                    "**Project:** ANSA (Advanced Network Security Analyzer)  \n",
                    "**Module Series:** 1 to 7 End-to-End Cyber AI Pipeline\n"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.11"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    for ctype, content in cells_data:
        if ctype == "markdown":
            nb["cells"].append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in content.split("\n")]
            })
        elif ctype == "code":
            nb["cells"].append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in content.split("\n")]
            })
            
    with open(NOTEBOOKS_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created notebook: {filename}")

# 1. 01_EDA_and_Preprocessing.ipynb
create_notebook(
    "01_EDA_and_Preprocessing.ipynb",
    "01. Exploratory Data Analysis & Data Preprocessing",
    "Comprehensive exploration of CICIDS2017 network flow statistics, cleaning infinities, handling class distributions and scaling.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_dataset
from src.preprocess import NetworkDataPreprocessor"""),
        ("markdown", "### 1. Ingest Dataset & Inspect Feature Schema"),
        ("code", """df = load_dataset()
print("Dataset Shape:", df.shape)
df.head()"""),
        ("markdown", "### 2. Inspect Target Class Distributions"),
        ("code", """print(df['Label'].value_counts())
plt.figure(figsize=(10, 4))
df['Label'].value_counts().plot(kind='bar', color='#06B6D4')
plt.title('Network Flow Class Distribution')
plt.ylabel('Flow Count')
plt.show()"""),
        ("markdown", "### 3. Check for Infinite and Missing Values"),
        ("code", """preprocessor = NetworkDataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
print("X_train scaled shape:", X_train.shape)
print("Any NaNs remaining?", np.isnan(X_train).any())"""),
    ]
)

# 2. 02_Feature_Engineering.ipynb
create_notebook(
    "02_Feature_Engineering.ipynb",
    "02. Feature Engineering & Class Balancing (SMOTE)",
    "Feature correlation analysis, SMOTE oversampling for rare minority attack classes, and robust feature normalization.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

import pandas as pd
import numpy as np
from src.data_loader import load_dataset
from src.preprocess import NetworkDataPreprocessor
from imblearn.over_sampling import SMOTE"""),
        ("markdown", "### 1. Feature Correlation Matrix"),
        ("code", """df = load_dataset()
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.iloc[:, :12].corr()
corr.style.background_gradient(cmap='coolwarm')"""),
        ("markdown", "### 2. Apply SMOTE to Balance Minority Attack Classes"),
        ("code", """preprocessor = NetworkDataPreprocessor(use_smote=True)
X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
print("Post-SMOTE class distribution:", np.bincount(y_train))""")
    ]
)

# 3. 03_Supervised_Models.ipynb
create_notebook(
    "03_Supervised_Models.ipynb",
    "03. Supervised Model Training (XGBoost, Random Forest, PyTorch MLP)",
    "Training and comparing state-of-the-art supervised classifiers for signature-based network intrusion detection.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

from src.data_loader import load_dataset
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import XGBoostClassifierWrapper, RandomForestWrapper, PyTorchMLPWrapper
from src.utils import evaluate_classifier_performance"""),
        ("markdown", "### 1. Load Data & Train XGBoost"),
        ("code", """df = load_dataset()
preprocessor = NetworkDataPreprocessor(use_smote=True)
X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

xgb = XGBoostClassifierWrapper()
xgb.fit(X_train, y_train)
preds = xgb.predict(X_test)
probs = xgb.predict_proba(X_test)
perf = evaluate_classifier_performance(y_test, preds, probs)
print("XGBoost Test Accuracy:", perf['accuracy'])
print("XGBoost Macro F1:", perf['macro_f1'])""")
    ]
)

# 4. 04_Autoencoder_Anomaly.ipynb
create_notebook(
    "04_Autoencoder_Anomaly.ipynb",
    "04. Unsupervised Deep Autoencoder for Zero-Day Anomaly Detection",
    "Training a Deep Autoencoder on purely BENIGN network flows to detect zero-day exploits through reconstruction MSE error.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

import numpy as np
from src.data_loader import load_dataset
from src.preprocess import NetworkDataPreprocessor
from src.models.autoencoder import AutoencoderAnomalyDetector"""),
        ("markdown", "### 1. Train Autoencoder on Benign Baseline"),
        ("code", """df = load_dataset()
preprocessor = NetworkDataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

benign_idx = preprocessor.label_encoder.transform(["BENIGN"])[0]
X_benign = X_train[y_train == benign_idx]

ae = AutoencoderAnomalyDetector(epochs=15)
ae.fit(X_benign)
print("Calibrated Anomaly Threshold (τ):", ae.threshold)"""),
        ("markdown", "### 2. Predict Out-of-Distribution Zero-Day Anomalies"),
        ("code", """is_anomaly, errors = ae.predict_anomaly(X_test)
print(f"Detected {np.sum(is_anomaly)} anomalies out of {len(X_test)} test flows.")""")
    ]
)

# 5. 05_Ensemble_System.ipynb
create_notebook(
    "05_Ensemble_System.ipynb",
    "05. Hybrid Hierarchical Ensemble Decision System",
    "Unifying Supervised Multi-Class Classifiers with Unsupervised Autoencoder anomaly scores for unified SOC triage.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

from src.ensemble import HybridDecisionEngine
from src.preprocess import NetworkDataPreprocessor
from src.data_loader import load_dataset"""),
        ("markdown", "### 1. Initialize Hybrid Decision Engine"),
        ("code", """engine = HybridDecisionEngine.load_full_pipeline()
preprocessor = NetworkDataPreprocessor.load()

df = load_dataset().sample(n=10)
X_scaled = preprocessor.transform_dataframe(df)
results = engine.analyze_flow(X_scaled)
for r in results:
    print(f"Flow Verdict: {r['final_label']} | Severity: {r['severity']} | Risk: {r['risk_score']}/100")""")
    ]
)

# 6. 06_XAI_SHAP_LIME.ipynb
create_notebook(
    "06_XAI_SHAP_LIME.ipynb",
    "06. Explainable AI (XAI) using SHAP and LIME",
    "Generating Shapley values, feature impact rankings, and LIME local surrogate rules for SOC analyst forensic transparency.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

from src.models.supervised import XGBoostClassifierWrapper
from src.xai_engine import XAIEngine
from src.preprocess import NetworkDataPreprocessor
from src.data_loader import load_dataset"""),
        ("markdown", "### 1. Initialize XAI Engine on XGBoost"),
        ("code", """xgb = XGBoostClassifierWrapper.load()
preprocessor = NetworkDataPreprocessor.load()
df = load_dataset()
X_scaled = preprocessor.transform_dataframe(df)

xai = XAIEngine(model=xgb, background_data=X_scaled[:100], model_type="tree")
sample_packet = X_scaled[0:1]
exp = xai.explain_flow_shap(sample_packet)
print("Top driving features:", exp['top_features'])""")
    ]
)

# 7. 07_Adversarial_ML.ipynb
create_notebook(
    "07_Adversarial_ML.ipynb",
    "07. Adversarial Machine Learning (FGSM/PGD & Adversarial Training)",
    "Simulating evasion perturbations against neural IDS models and hardening with Adversarial Training.",
    [
        ("code", """import sys
from pathlib import Path
sys.path.append(str(Path.cwd().parent))

from src.models.supervised import PyTorchMLPWrapper
from src.adversarial import AdversarialEngine
from src.preprocess import NetworkDataPreprocessor
from src.data_loader import load_dataset"""),
        ("markdown", "### 1. FGSM & PGD Evasion Attack Simulation"),
        ("code", """mlp = PyTorchMLPWrapper.load()
adv = AdversarialEngine(mlp)
preprocessor = NetworkDataPreprocessor.load()
df = load_dataset()
X_scaled = preprocessor.transform_dataframe(df)
y = preprocessor.label_encoder.transform(df['Label'])

robustness = adv.evaluate_robustness(X_scaled[:200], y[:200], epsilons=[0.01, 0.05, 0.10, 0.20])
print("Clean Accuracy:", robustness['clean_accuracy'])
print("FGSM Accuracies:", robustness['fgsm_accuracies'])""")
    ]
)

print("All 7 Starter Notebooks Created Successfully!")
