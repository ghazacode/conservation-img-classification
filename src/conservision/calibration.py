"""Temperature scaling: post-hoc probability calibration for a lower log loss."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .utils import clip_and_normalise, load_json, save_json, softmax


class TemperatureScaler:
    """Learns one scalar T so that softmax(logits / T) is well calibrated.

    Fine-tuned networks tend to be over-confident, and log loss punishes confident
    mistakes hard. Dividing logits by T > 1 softens them. Because T is a single
    number, the predicted class (argmax) never changes, so accuracy is unaffected.
    """

    def __init__(self, temperature: float = 1.0, eps: float = 1e-6):
        self.temperature = float(temperature)
        self.eps = eps

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> "TemperatureScaler":
        # Copy into fresh arrays: pandas can hand back read-only views, which torch warns about.
        z = torch.tensor(np.array(logits, dtype=np.float64))
        y = torch.tensor(np.array(labels, dtype=np.int64))
        # Optimise log(T) so T stays positive without constraints.
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(z / log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(np.clip(log_t.exp().item(), 0.05, 20.0))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return clip_and_normalise(softmax(logits, self.temperature), self.eps)

    def save(self, path: Path) -> None:
        save_json({"temperature": self.temperature}, path)

    @classmethod
    def load(cls, path: Path) -> "TemperatureScaler":
        return cls(load_json(path)["temperature"])
