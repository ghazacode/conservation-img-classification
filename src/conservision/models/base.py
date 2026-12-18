"""BaseClassifier: the interface every fine-tuned model backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..transforms import ImagePreprocessor
from ..utils import get_logger


class BaseClassifier(ABC):
    """fit / load / predict_logits, so the pipeline never depends on one library.

    Backends return LOGITS (not probabilities) so one shared TemperatureScaler can
    calibrate any of them.
    """

    name: str = "base"

    def __init__(self, cfg: Config, device: torch.device, run_dir: Path, fold: int):
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.fold = fold  # -1 = the model retrained on 100% of the training data
        self.classes = cfg.classes
        self.preprocessor = ImagePreprocessor(cfg.preprocess.crop_bottom_ratio)
        self.logger = get_logger()
        self.best_epoch: int | None = None  # filled by fit()/load(), logged in experiments.csv
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "best.pt"

    def is_trained(self) -> bool:
        return self.checkpoint_path.exists()

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None, stop_after: int | None = None) -> list[dict]:
        """Train on train_df, select the best epoch on val_df, save best.pt. Returns history.

        val_df=None (100%-data mode): train `stop_after` epochs, save the final weights.
        """

    @abstractmethod
    def load(self) -> "BaseClassifier":
        """Load the best checkpoint from run_dir."""

    @abstractmethod
    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        """(N, n_classes) logits in config class order, for the rows of df."""
