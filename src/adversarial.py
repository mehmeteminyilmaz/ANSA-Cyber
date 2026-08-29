import os
import joblib
import numpy as np
from typing import Dict, Any, List, Tuple, Optional

from src.models.supervised import PyTorchMLPWrapper
from src.config import ADVERSARIAL_PARAMS, MODELS_DIR

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

class AdversarialEngine:
    """
    Adversarial Machine Learning Engine.
    Simulates evasion attacks (FGSM, PGD) against deep neural network IDS models
    and implements Adversarial Training defenses to harden model robustness.
    """
    def __init__(self, pytorch_wrapper: PyTorchMLPWrapper):
        self.wrapper = pytorch_wrapper
        self.model = pytorch_wrapper.model
        self.use_torch = getattr(pytorch_wrapper, "_use_torch", False) and HAS_TORCH
        if self.use_torch:
            self.device = pytorch_wrapper.device

    def fgsm_attack(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 0.1
    ) -> np.ndarray:
        """
        Fast Gradient Sign Method (FGSM).
        Generates adversarial examples by taking a single step in the gradient sign direction.
        """
        if self.use_torch:
            self.model.eval()
            X_t = torch.tensor(X, dtype=torch.float32, requires_grad=True, device=self.device)
            y_t = torch.tensor(y, dtype=torch.long, device=self.device)
            
            criterion = nn.CrossEntropyLoss()
            outputs = self.model(X_t)
            loss = criterion(outputs, y_t)
            
            self.model.zero_grad()
            loss.backward()
            
            data_grad = X_t.grad.data
            perturbed = X_t + epsilon * data_grad.sign()
            return perturbed.detach().cpu().numpy()
        else:
            # Numerical Gradient Approximation for black-box/sklearn fallback
            grad = np.zeros_like(X)
            delta = 1e-4
            for j in range(X.shape[1]):
                X_plus = X.copy()
                X_plus[:, j] += delta
                p_orig = self.wrapper.predict_proba(X)
                p_plus = self.wrapper.predict_proba(X_plus)
                grad[:, j] = (p_plus[np.arange(len(y)), y] - p_orig[np.arange(len(y)), y]) / delta
            # Evasion: minimize target class probability
            perturbed = X - epsilon * np.sign(grad)
            return perturbed

    def pgd_attack(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 0.1,
        alpha: float = 0.02,
        num_steps: int = 10
    ) -> np.ndarray:
        """
        Projected Gradient Descent (PGD) Attack.
        Multi-step iterative attack with projection back onto the epsilon-ball around X.
        """
        if self.use_torch:
            self.model.eval()
            X_orig = torch.tensor(X, dtype=torch.float32, device=self.device)
            y_t = torch.tensor(y, dtype=torch.long, device=self.device)
            
            X_adv = X_orig.clone().detach() + torch.FloatTensor(*X.shape).uniform_(-epsilon, epsilon).to(self.device)
            criterion = nn.CrossEntropyLoss()
            
            for _ in range(num_steps):
                X_adv.requires_grad = True
                outputs = self.model(X_adv)
                loss = criterion(outputs, y_t)
                
                self.model.zero_grad()
                loss.backward()
                
                eta = alpha * X_adv.grad.data.sign()
                X_adv = X_adv.detach() + eta
                eta = torch.clamp(X_adv - X_orig, min=-epsilon, max=epsilon)
                X_adv = X_orig + eta
                
            return X_adv.detach().cpu().numpy()
        else:
            X_adv = X.copy() + np.random.uniform(-epsilon, epsilon, size=X.shape)
            for _ in range(num_steps):
                X_step = self.fgsm_attack(X_adv, y, epsilon=alpha)
                eta = np.clip(X_step - X, -epsilon, epsilon)
                X_adv = X + eta
            return X_adv

    def evaluate_robustness(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epsilons: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Evaluates model accuracy and Attack Success Rate (ASR) across various epsilon budgets.
        """
        eps_list = epsilons or ADVERSARIAL_PARAMS["epsilons"]
        clean_preds = self.wrapper.predict(X_test)
        clean_acc = float(np.mean(clean_preds == y_test))
        
        results = {
            "clean_accuracy": round(clean_acc, 4),
            "epsilons": eps_list,
            "fgsm_accuracies": [],
            "fgsm_asr": [],
            "pgd_accuracies": [],
            "pgd_asr": []
        }
        
        correct_mask = (clean_preds == y_test)
        X_corr = X_test[correct_mask]
        y_corr = y_test[correct_mask]
        
        for eps in eps_list:
            # 1. FGSM
            X_fgsm = self.fgsm_attack(X_test, y_test, epsilon=eps)
            preds_fgsm = self.wrapper.predict(X_fgsm)
            acc_fgsm = float(np.mean(preds_fgsm == y_test))
            
            if len(X_corr) > 0:
                X_corr_fgsm = self.fgsm_attack(X_corr, y_corr, epsilon=eps)
                preds_corr_fgsm = self.wrapper.predict(X_corr_fgsm)
                asr_fgsm = float(np.mean(preds_corr_fgsm != y_corr))
            else:
                asr_fgsm = 1.0
                
            results["fgsm_accuracies"].append(round(acc_fgsm, 4))
            results["fgsm_asr"].append(round(asr_fgsm, 4))
            
            # 2. PGD
            X_pgd = self.pgd_attack(X_test, y_test, epsilon=eps)
            preds_pgd = self.wrapper.predict(X_pgd)
            acc_pgd = float(np.mean(preds_pgd == y_test))
            
            if len(X_corr) > 0:
                X_corr_pgd = self.pgd_attack(X_corr, y_corr, epsilon=eps)
                preds_corr_pgd = self.wrapper.predict(X_corr_pgd)
                asr_pgd = float(np.mean(preds_corr_pgd != y_corr))
            else:
                asr_pgd = 1.0
                
            results["pgd_accuracies"].append(round(acc_pgd, 4))
            results["pgd_asr"].append(round(asr_pgd, 4))
            
        return results

    def train_adversarially_robust_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 15,
        epsilon: float = 0.1,
        save_path: Optional[str] = None
    ) -> PyTorchMLPWrapper:
        """
        Performs Adversarial Training.
        Generates online adversarial perturbations during mini-batch training.
        """
        robust_wrapper = PyTorchMLPWrapper(
            input_dim=self.wrapper.input_dim,
            num_classes=self.wrapper.num_classes,
            hidden_dims=self.wrapper.hidden_dims,
            lr=0.001,
            batch_size=128,
            epochs=epochs
        )
        
        if self.use_torch:
            model = robust_wrapper.model
            model.train()
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
            
            X_t = torch.tensor(X_train, dtype=torch.float32)
            y_t = torch.tensor(y_train, dtype=torch.long)
            dataset = TensorDataset(X_t, y_t)
            loader = DataLoader(dataset, batch_size=128, shuffle=True)
            
            for epoch in range(epochs):
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    
                    optimizer.zero_grad()
                    out_clean = model(batch_x)
                    loss_clean = criterion(out_clean, batch_y)
                    
                    batch_x.requires_grad = True
                    out_for_grad = model(batch_x)
                    loss_grad = criterion(out_for_grad, batch_y)
                    model.zero_grad()
                    loss_grad.backward()
                    
                    x_adv = batch_x.detach() + epsilon * batch_x.grad.data.sign()
                    out_adv = model(x_adv)
                    loss_adv = criterion(out_adv, batch_y)
                    
                    total_loss = 0.5 * loss_clean + 0.5 * loss_adv
                    optimizer.zero_grad()
                    total_loss.backward()
                    optimizer.step()
        else:
            # Augment training set with FGSM perturbed data
            X_adv = self.fgsm_attack(X_train, y_train, epsilon=epsilon)
            X_augmented = np.vstack([X_train, X_adv])
            y_augmented = np.concatenate([y_train, y_train])
            robust_wrapper.fit(X_augmented, y_augmented)
            
        robust_wrapper.is_trained = True
        path = save_path or str(MODELS_DIR / "pytorch_mlp_robust.pt")
        robust_wrapper.save(path)
        return robust_wrapper
