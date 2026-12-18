"""SoftmaxRegression: multinomial logistic regression trained on the GPU.

Used by the frozen-feature probe and the level-1 stacker. It is the
same model as scikit-learn's LogisticRegression (L2-regularised softmax), but
full-batch LBFGS on the GPU fits 16k x 2k features in seconds instead of minutes,
which makes it cheap to try many regularisation strengths and all 5 folds.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class SoftmaxRegression:
    def __init__(self, l2: float, max_iter: int = 300, device: torch.device | str = "cpu"):
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.device = torch.device(device)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.weight: torch.Tensor | None = None  # (D, K) in STANDARDISED feature space
        self.bias: torch.Tensor | None = None  # (K,)

    # ------------------------------------------------------------------ fit
    def _standardise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "SoftmaxRegression":
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        t = torch.tensor(np.asarray(y, dtype=np.int64), device=self.device)  # a copy: label arrays from pandas can be read-only
        # Standardise each feature: makes one L2 strength meaningful for every backbone.
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-6)
        z = self._standardise(x)

        w = torch.zeros(z.shape[1], n_classes, device=self.device, requires_grad=True)
        b = torch.zeros(n_classes, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [w, b], lr=1.0, max_iter=self.max_iter, tolerance_grad=1e-6, tolerance_change=1e-9,
            history_size=20, line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            # Mean cross-entropy + L2 on the weights (not the bias), like sklearn with C = 1 / (n * l2).
            loss = F.cross_entropy(z @ w + b, t) + 0.5 * self.l2 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.weight, self.bias = w.detach(), b.detach()
        return self

    # -------------------------------------------------------------- predict
    def decision_function(self, X: np.ndarray, batch: int = 8192) -> np.ndarray:
        """Logits (N, K)."""
        out = []
        for start in range(0, len(X), batch):
            x = torch.as_tensor(np.asarray(X[start : start + batch], dtype=np.float32), device=self.device)
            out.append((self._standardise(x) @ self.weight + self.bias).cpu())
        return torch.cat(out).numpy()

    def raw_space_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(K, D) weight and (K,) bias that act on UNstandardised features.

        Used for LP-FT: the probe becomes the initial classifier head of the
        fine-tuned model, whose head sees raw (unstandardised) features.
        """
        w_raw = (self.weight / self.std[:, None]).T
        b_raw = self.bias - (self.mean / self.std) @ self.weight
        return w_raw.cpu(), b_raw.cpu()
