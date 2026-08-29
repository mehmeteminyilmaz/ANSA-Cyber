import pytest
import numpy as np
from src.data_loader import generate_synthetic_cicids2017
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import XGBoostClassifierWrapper
from src.xai_engine import XAIEngine

def test_shap_explanations():
    df = generate_synthetic_cicids2017(n_samples=150)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    
    xgb = XGBoostClassifierWrapper(n_estimators=10)
    xgb.fit(X_train, y_train)
    
    xai = XAIEngine(model=xgb, background_data=X_train[:30], model_type="tree")
    sample = X_test[0:1]
    
    shap_exp = xai.explain_flow_shap(sample, top_k=5)
    assert "top_features" in shap_exp
    assert len(shap_exp["top_features"]) <= 5
    assert "target_class" in shap_exp

def test_lime_explanations():
    df = generate_synthetic_cicids2017(n_samples=150)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    
    xgb = XGBoostClassifierWrapper(n_estimators=10)
    xgb.fit(X_train, y_train)
    
    xai = XAIEngine(model=xgb, background_data=X_train[:30], model_type="tree")
    sample = X_test[0:1]
    
    lime_rules = xai.explain_flow_lime(sample, xgb.predict_proba, top_k=4)
    assert len(lime_rules) <= 4
