import pytest
import numpy as np
import pandas as pd
from src.data_loader import generate_synthetic_cicids2017
from src.preprocess import NetworkDataPreprocessor
from src.config import FEATURES, ATTACK_CLASSES

def test_synthetic_data_generation():
    df = generate_synthetic_cicids2017(n_samples=200)
    assert len(df) == 200
    assert "Label" in df.columns
    for feat in FEATURES:
        assert feat in df.columns
    assert set(df["Label"].unique()).issubset(set(ATTACK_CLASSES))

def test_preprocessor_fit_transform():
    df = generate_synthetic_cicids2017(n_samples=300)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df, test_size=0.2)
    
    assert X_train.shape[1] == len(FEATURES)
    assert X_test.shape[1] == len(FEATURES)
    assert not np.isnan(X_train).any()
    assert not np.isinf(X_train).any()
    assert preprocessor.is_fitted

def test_preprocessor_single_transform():
    df = generate_synthetic_cicids2017(n_samples=100)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    preprocessor.fit_transform(df)
    
    single_packet = {f: 10.0 for f in FEATURES}
    vec = preprocessor.transform_single(single_packet)
    assert vec.shape == (1, len(FEATURES))
