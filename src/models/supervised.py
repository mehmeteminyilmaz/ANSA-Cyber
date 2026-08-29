import os
import joblib
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.config import SUPERVISED_PARAMS, MODELS_DIR, ATTACK_CLASSES, SEED

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class PyTorchMLP(nn.Module):
        """Deep Multi-Layer Perceptron for Network Flow Attack Classification."""
        def __init__(self, input_dim: int, num_classes: int, hidden_dims: List[int] = [128, 64, 32]):
            super().__init__()
            layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev_dim, h))
                layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))
                prev_dim = h
                
            layers.append(nn.Linear(prev_dim, num_classes))
            self.network = nn.Sequential(*layers)
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x)
else:
    class PyTorchMLP:
        pass


class PyTorchMLPWrapper:
    """Scikit-learn compatible wrapper for PyTorch MLP with Scikit-Learn MLP fallback."""
    def __init__(
        self,
        input_dim: int = 40,
        num_classes: int = len(ATTACK_CLASSES),
        hidden_dims: List[int] = [128, 64, 32],
        lr: float = 0.001,
        batch_size: int = 128,
        epochs: int = 20
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.is_trained = False
        
        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = PyTorchMLP(input_dim, num_classes, hidden_dims).to(self.device)
            self._use_torch = True
        else:
            self.model = MLPClassifier(
                hidden_layer_sizes=tuple(hidden_dims),
                learning_rate_init=lr,
                max_iter=epochs * 5,
                random_state=SEED
            )
            self._use_torch = False

    def fit(self, X: np.ndarray, y: np.ndarray, val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None):
        if self._use_torch:
            self.model.train()
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
            
            X_t = torch.tensor(X, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.long)
            
            dataset = TensorDataset(X_t, y_t)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            
            for epoch in range(self.epochs):
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    optimizer.zero_grad()
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
        else:
            self.model.fit(X, y)
            
        self.is_trained = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._use_torch:
            self.model.eval()
            X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                logits = self.model(X_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            return probs
        else:
            return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def save(self, filepath: Optional[str] = None):
        path = filepath or str(MODELS_DIR / "pytorch_mlp.pt")
        if self._use_torch:
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "input_dim": self.input_dim,
                "num_classes": self.num_classes,
                "hidden_dims": self.hidden_dims
            }, path)
        else:
            joblib.dump(self, path.replace(".pt", ".joblib"))

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "PyTorchMLPWrapper":
        path = filepath or str(MODELS_DIR / "pytorch_mlp.pt")
        if HAS_TORCH and os.path.exists(path):
            checkpoint = torch.load(path, map_location=torch.device("cpu"))
            wrapper = cls(
                input_dim=checkpoint["input_dim"],
                num_classes=checkpoint["num_classes"],
                hidden_dims=checkpoint["hidden_dims"]
            )
            wrapper.model.load_state_dict(checkpoint["model_state_dict"])
            wrapper.model.eval()
            wrapper.is_trained = True
            return wrapper
        elif os.path.exists(path.replace(".pt", ".joblib")):
            return joblib.load(path.replace(".pt", ".joblib"))
        else:
            return cls()


class XGBoostClassifierWrapper:
    """Optimized XGBoost Classifier for Network Intrusion Detection."""
    def __init__(self, **params):
        default_params = SUPERVISED_PARAMS["xgb"].copy()
        default_params.update(params)
        self.model = XGBClassifier(**default_params)
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> np.ndarray:
        return self.model.feature_importances_

    def save(self, filepath: Optional[str] = None):
        path = filepath or str(MODELS_DIR / "xgboost_model.joblib")
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "XGBoostClassifierWrapper":
        path = filepath or str(MODELS_DIR / "xgboost_model.joblib")
        wrapper = cls()
        wrapper.model = joblib.load(path)
        wrapper.is_trained = True
        return wrapper


class RandomForestWrapper:
    """Random Forest Classifier for Network Intrusion Detection."""
    def __init__(self, **params):
        default_params = SUPERVISED_PARAMS["rf"].copy()
        default_params.update(params)
        self.model = RandomForestClassifier(**default_params)
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> np.ndarray:
        return self.model.feature_importances_

    def save(self, filepath: Optional[str] = None):
        path = filepath or str(MODELS_DIR / "random_forest.joblib")
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "RandomForestWrapper":
        path = filepath or str(MODELS_DIR / "random_forest.joblib")
        wrapper = cls()
        wrapper.model = joblib.load(path)
        wrapper.is_trained = True
        return wrapper
