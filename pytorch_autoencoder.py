"""PyTorch deep learning TransactionAutoencoder trained strictly on normal transactions."""

from __future__ import annotations

import threading
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TransactionAutoencoder(nn.Module):
    """Symmetric bottleneck autoencoder scoring anomalies via reconstruction error."""

    def __init__(self, in_dim: int, latent_dim: int = 6) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.GELU(),
            nn.Linear(16, 32),
            nn.GELU(),
            nn.Linear(32, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class PyTorchAnomalyDetector:
    """Thread-safe trainer and reconstruction-error anomaly scorer."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._lock = threading.Lock()
        self.model: TransactionAutoencoder | None = None
        self.loss_history: List[float] = []
        self.score_scale: float = 1.0
        self.score_offset: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 28,
        lr: float = 3e-3,
    ) -> Dict[str, float]:
        with self._lock:
            torch.manual_seed(self.seed)
            normal_X = X_train[y_train == 0]
            if len(normal_X) < 32:
                normal_X = X_train

            in_dim = int(X_train.shape[1])
            self.model = TransactionAutoencoder(in_dim=in_dim, latent_dim=6)
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
            criterion = nn.MSELoss()

            ds = TensorDataset(torch.from_numpy(normal_X.astype(np.float32)))
            loader = DataLoader(ds, batch_size=128, shuffle=True)

            self.loss_history.clear()
            t0 = time.perf_counter()
            self.model.train()
            for _ in range(epochs):
                epoch_loss = 0.0
                batches = 0
                for (batch_x,) in loader:
                    optimizer.zero_grad()
                    recon = self.model(batch_x)
                    loss = criterion(recon, batch_x)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.item())
                    batches += 1
                self.loss_history.append(round(epoch_loss / max(1, batches), 5))

            self.model.eval()
            val_normal = X_val[y_val == 0]
            raw_val_err = self._raw_errors_locked(val_normal if len(val_normal) > 10 else X_val)
            self.score_offset = float(np.percentile(raw_val_err, 85))
            iqr = float(np.percentile(raw_val_err, 95) - np.percentile(raw_val_err, 50))
            self.score_scale = max(0.05, iqr)

            return {
                "train_ms": round((time.perf_counter() - t0) * 1000, 1),
                "initial_loss": self.loss_history[0],
                "final_loss": self.loss_history[-1],
            }

    @torch.no_grad()
    def _raw_errors_locked(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        tensor_x = torch.from_numpy(X.astype(np.float32))
        recon = self.model(tensor_x)
        mse = torch.mean((tensor_x - recon) ** 2, dim=1)
        return mse.numpy()

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly probabilities in (0, 1) calibrated from validation normal MSE."""
        with self._lock:
            raw_err = self._raw_errors_locked(X)
            z = (raw_err - self.score_offset) / self.score_scale
            probs = 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))
            return probs.astype(np.float64)

    def raw_reconstruction_mse(self, X: np.ndarray) -> np.ndarray:
        with self._lock:
            return self._raw_errors_locked(X)
