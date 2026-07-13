"""
Tête d'anomalie légère — TensorFlow (si dispo) sinon fallback NumPy/PyTorch.

Prend une fenêtre de vitesses / déplacements et produit un score d'anomalie 0..1.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

_TF = None
_TORCH = None

try:
    import tensorflow as tf

    _TF = tf
except Exception:
    _TF = None

try:
    import torch
    import torch.nn as nn

    _TORCH = torch
except Exception:
    _TORCH = None


class _TorchAutoencoder(nn.Module if _TORCH else object):  # type: ignore
    def __init__(self, dim: int = 16):
        if not _TORCH:
            return
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, dim),
        )

    def forward(self, x):
        return self.net(x)


class AnomalyHead:
    """Score d'anomalie sur features de mouvement (vitesse, variance, zone)."""

    def __init__(self, window: int = 16, use_tf: bool = True):
        self.window = window
        self.backend = "numpy"
        self._tf_model = None
        self._torch_model = None
        self._buf: List[float] = []

        if use_tf and _TF is not None:
            self._tf_model = self._build_tf()
            self.backend = "tensorflow"
        elif _TORCH is not None:
            self._torch_model = _TorchAutoencoder(dim=16)
            self._torch_model.eval()
            self.backend = "pytorch"

    def _build_tf(self):
        inp = _TF.keras.Input(shape=(16,))
        x = _TF.keras.layers.Dense(8, activation="relu")(inp)
        x = _TF.keras.layers.Dense(4, activation="relu")(x)
        x = _TF.keras.layers.Dense(8, activation="relu")(x)
        out = _TF.keras.layers.Dense(16)(x)
        model = _TF.keras.Model(inp, out)
        # Poids aléatoires non entraînés = baseline pédagogique
        return model

    def _features(self, speeds: List[float], zone_ratio: float) -> np.ndarray:
        arr = np.zeros(16, dtype=np.float32)
        if speeds:
            s = np.array(speeds[-self.window :], dtype=np.float32)
            arr[0] = float(np.mean(s))
            arr[1] = float(np.std(s)) if len(s) > 1 else 0.0
            arr[2] = float(np.max(s))
            arr[3] = float(np.min(s))
            arr[4] = zone_ratio
            n = min(11, len(s))
            arr[5 : 5 + n] = s[-n:]
        return arr

    def update_speed(self, speed: float) -> None:
        self._buf.append(float(speed))
        if len(self._buf) > 120:
            self._buf = self._buf[-120:]

    def score(self, zone_ratio: float = 0.0) -> float:
        feat = self._features(self._buf, zone_ratio)
        x = feat.reshape(1, -1)

        if self._tf_model is not None:
            recon = self._tf_model.predict(x, verbose=0)[0]
            err = float(np.mean((feat - recon) ** 2))
            return float(min(1.0, err / 50.0 + (feat[2] / 200.0) + zone_ratio * 0.3))

        if self._torch_model is not None and _TORCH is not None:
            with _TORCH.no_grad():
                t = _TORCH.from_numpy(x)
                recon = self._torch_model(t).numpy()[0]
            err = float(np.mean((feat - recon) ** 2))
            return float(min(1.0, err / 50.0 + (feat[2] / 200.0) + zone_ratio * 0.3))

        # Fallback heuristique
        mean_s = feat[0]
        max_s = feat[2]
        return float(min(1.0, mean_s / 150.0 * 0.4 + max_s / 200.0 * 0.4 + zone_ratio * 0.3))
