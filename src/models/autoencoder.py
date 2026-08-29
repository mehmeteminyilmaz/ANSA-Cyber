import os
import joblib
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from sklearn.decomposition import PCA

from src.config import AUTOENCODER_PARAMS, MODELS_DIR

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class DeepAutoencoder(nn.Module):
        """
        Symmetric Deep Autoencoder architecture for network traffic anomaly detection.
        Compresses network flows into a low-dimensional latent bottleneck and reconstructs them.
        """
        def __init__(self, input_dim: int = 40, latent_dim: int = 8, hidden_dims: List[int] = [64, 32, 16]):
            super().__init__()
            
            # Encoder
            encoder_layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.BatchNorm1d(h))
                encoder_layers.append(nn.LeakyReLU(0.1))
                prev_dim = h
            encoder_layers.append(nn.Linear(prev_dim, latent_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Decoder
            decoder_layers = []
            prev_dim = latent_dim
            for h in reversed(hidden_dims):
                decoder_layers.append(nn.Linear(prev_dim, h))
                decoder_layers.append(nn.BatchNorm1d(h))
                decoder_layers.append(nn.LeakyReLU(0.1))
                prev_dim = h
            decoder_layers.append(nn.Linear(prev_dim, input_dim))
            self.decoder = nn.Sequential(*decoder_layers)
            
        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return self.encoder(x)
            
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = self.encoder(x)
            x_recon = self.decoder(z)
            return x_recon
else:
    class DeepAutoencoder:
        pass


class AutoencoderAnomalyDetector:
    """
    Unsupervised Zero-Day Anomaly Detection Engine.
    Trained strictly on Benign traffic. Calculates sample reconstruction MSE error.
    """
    def __init__(
        self,
        input_dim: int = 40,
        latent_dim: int = AUTOENCODER_PARAMS["latent_dim"],
        hidden_dims: List[int] = AUTOENCODER_PARAMS["hidden_dims"],
        lr: float = AUTOENCODER_PARAMS["learning_rate"],
        batch_size: int = AUTOENCODER_PARAMS["batch_size"],
        epochs: int = AUTOENCODER_PARAMS["epochs"],
        percentile_threshold: float = AUTOENCODER_PARAMS["anomaly_percentile_threshold"]
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.percentile_threshold = percentile_threshold
        self.threshold = 0.5
        self.is_trained = False
        
        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = DeepAutoencoder(input_dim, latent_dim, hidden_dims).to(self.device)
            self._use_torch = True
        else:
            self.model = PCA(n_components=latent_dim, random_state=42)
            self._use_torch = False

    def fit(self, X_benign: np.ndarray, val_split: float = 0.15):
        """
        Trains Autoencoder strictly on normal / benign traffic.
        """
        n_val = int(len(X_benign) * val_split)
        X_train = X_benign[:-n_val] if n_val > 0 else X_benign
        X_val = X_benign[-n_val:] if n_val > 0 else X_benign
        
        if self._use_torch:
            self.model.train()
            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
            
            train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            
            for epoch in range(self.epochs):
                for (batch_x,) in train_loader:
                    batch_x = batch_x.to(self.device)
                    optimizer.zero_grad()
                    recon = self.model(batch_x)
                    loss = criterion(recon, batch_x)
                    loss.backward()
                    optimizer.step()
        else:
            self.model.fit(X_train)
            
        # Calibrate reconstruction threshold on validation benign samples
        val_errors = self.get_reconstruction_error(X_val)
        self.threshold = float(np.percentile(val_errors, self.percentile_threshold))
        self.is_trained = True

    def get_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Calculates per-sample Mean Squared Error (MSE) reconstruction loss.
        """
        if self._use_torch:
            self.model.eval()
            X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                reconstructed = self.model(X_t)
                mse = torch.mean((X_t - reconstructed) ** 2, dim=1).cpu().numpy()
            return mse
        else:
            # PCA Reconstruction: X_recon = pca.inverse_transform(pca.transform(X))
            latent = self.model.transform(X)
            reconstructed = self.model.inverse_transform(latent)
            mse = np.mean((X - reconstructed) ** 2, axis=1)
            return mse

    def predict_anomaly(self, X: np.ndarray, custom_threshold: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        thresh = custom_threshold if custom_threshold is not None else self.threshold
        errors = self.get_reconstruction_error(X)
        is_anomaly = errors > thresh
        return is_anomaly, errors

    def get_latent_representations(self, X: np.ndarray) -> np.ndarray:
        if self._use_torch:
            self.model.eval()
            X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                latent = self.model.encode(X_t).cpu().numpy()
            return latent
        else:
            return self.model.transform(X)

    def save(self, filepath: Optional[str] = None):
        path = filepath or str(MODELS_DIR / "autoencoder.pt")
        if self._use_torch:
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "input_dim": self.input_dim,
                "latent_dim": self.latent_dim,
                "hidden_dims": self.hidden_dims,
                "threshold": self.threshold,
                "percentile_threshold": self.percentile_threshold
            }, path)
        else:
            joblib.dump(self, path.replace(".pt", ".joblib"))

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "AutoencoderAnomalyDetector":
        path = filepath or str(MODELS_DIR / "autoencoder.pt")
        if HAS_TORCH and os.path.exists(path):
            checkpoint = torch.load(path, map_location=torch.device("cpu"))
            detector = cls(
                input_dim=checkpoint["input_dim"],
                latent_dim=checkpoint["latent_dim"],
                hidden_dims=checkpoint["hidden_dims"],
                percentile_threshold=checkpoint.get("percentile_threshold", 95.0)
            )
            detector.model.load_state_dict(checkpoint["model_state_dict"])
            detector.threshold = checkpoint.get("threshold", 0.5)
            detector.model.eval()
            detector.is_trained = True
            return detector
        elif os.path.exists(path.replace(".pt", ".joblib")):
            return joblib.load(path.replace(".pt", ".joblib"))
        else:
            return cls()
