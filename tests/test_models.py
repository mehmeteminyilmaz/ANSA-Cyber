import pytest
import numpy as np
from src.data_loader import generate_synthetic_cicids2017
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import XGBoostClassifierWrapper, RandomForestWrapper, PyTorchMLPWrapper
from src.models.autoencoder import AutoencoderAnomalyDetector
from src.ensemble import HybridDecisionEngine

@pytest.fixture
def dataset():
    df = generate_synthetic_cicids2017(n_samples=250)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df, test_size=0.2)
    return X_train, X_test, y_train, y_test

def test_xgboost_training(dataset):
    X_train, X_test, y_train, y_test = dataset
    xgb = XGBoostClassifierWrapper(n_estimators=10)
    xgb.fit(X_train, y_train)
    preds = xgb.predict(X_test)
    assert len(preds) == len(y_test)
    probs = xgb.predict_proba(X_test)
    assert probs.shape[1] == 7

def test_random_forest_training(dataset):
    X_train, X_test, y_train, y_test = dataset
    rf = RandomForestWrapper(n_estimators=10)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    assert len(preds) == len(y_test)

def test_pytorch_mlp_training(dataset):
    X_train, X_test, y_train, y_test = dataset
    mlp = PyTorchMLPWrapper(input_dim=X_train.shape[1], num_classes=7, epochs=2)
    mlp.fit(X_train, y_train)
    preds = mlp.predict(X_test)
    assert len(preds) == len(y_test)

def test_autoencoder_anomaly_detection(dataset):
    X_train, X_test, y_train, y_test = dataset
    ae = AutoencoderAnomalyDetector(input_dim=X_train.shape[1], epochs=3)
    ae.fit(X_train)
    is_anomaly, errors = ae.predict_anomaly(X_test)
    assert len(is_anomaly) == len(X_test)
    assert len(errors) == len(X_test)
    assert (errors >= 0).all()
