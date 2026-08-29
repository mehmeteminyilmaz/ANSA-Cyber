import pytest
import numpy as np
from src.data_loader import generate_synthetic_cicids2017
from src.preprocess import NetworkDataPreprocessor
from src.models.supervised import PyTorchMLPWrapper
from src.adversarial import AdversarialEngine

def test_fgsm_and_pgd_attacks():
    df = generate_synthetic_cicids2017(n_samples=150)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    
    mlp = PyTorchMLPWrapper(input_dim=X_train.shape[1], num_classes=7, epochs=3)
    mlp.fit(X_train, y_train)
    
    adv = AdversarialEngine(mlp)
    sample_x = X_test[:5]
    sample_y = y_test[:5]
    
    # FGSM Attack
    adv_fgsm = adv.fgsm_attack(sample_x, sample_y, epsilon=0.1)
    assert adv_fgsm.shape == sample_x.shape
    assert not np.allclose(adv_fgsm, sample_x)
    
    # PGD Attack
    adv_pgd = adv.pgd_attack(sample_x, sample_y, epsilon=0.1, num_steps=3)
    assert adv_pgd.shape == sample_x.shape
    assert not np.allclose(adv_pgd, sample_x)

def test_robustness_evaluation():
    df = generate_synthetic_cicids2017(n_samples=150)
    preprocessor = NetworkDataPreprocessor(use_smote=False)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    
    mlp = PyTorchMLPWrapper(input_dim=X_train.shape[1], num_classes=7, epochs=2)
    mlp.fit(X_train, y_train)
    
    adv = AdversarialEngine(mlp)
    res = adv.evaluate_robustness(X_test[:20], y_test[:20], epsilons=[0.05, 0.15])
    assert "clean_accuracy" in res
    assert len(res["fgsm_accuracies"]) == 2
