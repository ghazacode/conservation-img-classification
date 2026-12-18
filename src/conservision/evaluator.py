"""Evaluator: competition metric (log loss) plus diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss

from .utils import clip_and_normalise


class Evaluator:
    def __init__(self, class_names: list[str], eps: float = 1e-6):
        self.class_names = class_names
        self.eps = eps

    def compute_metrics(self, probs: np.ndarray, labels: np.ndarray) -> dict:
        probs = clip_and_normalise(probs, self.eps)
        preds = probs.argmax(axis=1)
        all_labels = list(range(len(self.class_names)))
        report = classification_report(
            labels, preds, labels=all_labels, target_names=self.class_names, output_dict=True, zero_division=0
        )
        return {
            # Primary metric: exactly what the competition scores (lower is better).
            "log_loss": float(log_loss(labels, probs, labels=all_labels)),
            "accuracy": float(accuracy_score(labels, preds)),
            "n_samples": int(len(labels)),
            "per_class": {c: report[c] for c in self.class_names},
        }

    def plot_confusion_matrix(self, probs: np.ndarray, labels: np.ndarray, out_path: Path, title: str) -> Path:
        """Row-normalised confusion matrix: each row shows where one true class goes."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(self.class_names)
        cm = confusion_matrix(labels, probs.argmax(axis=1), labels=list(range(n)))
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

        fig, ax = plt.subplots(figsize=(8, 7))
        # One sequential hue, light -> dark: darker = larger share of the row.
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n), self.class_names, rotation=40, ha="right")
        ax.set_yticks(range(n), self.class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(n):
            for j in range(n):
                share = cm_norm[i, j]
                # Text uses neutral inks; switch to white only on the dark cells for contrast.
                ax.text(
                    j, i, f"{share:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                    color="white" if share > 0.55 else "#1f2328",
                )
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true class")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
