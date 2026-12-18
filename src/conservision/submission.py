"""SubmissionWriter: turns predictions into a valid competition CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .utils import clip_and_normalise


class SubmissionWriter:
    def __init__(self, format_csv: Path, class_names: list[str], eps: float = 1e-6):
        self.format = pd.read_csv(format_csv)
        self.class_names = class_names
        self.eps = eps
        self.columns = list(self.format.columns)
        if self.columns[0] != "id" or set(self.columns[1:]) != set(class_names):
            raise ValueError(f"submission_format columns {self.columns} do not match config classes.")

    def build(self, ids: Sequence[str], probs: np.ndarray) -> pd.DataFrame:
        if len(ids) != len(probs):
            raise ValueError("ids and probs must have the same length.")
        if set(ids) != set(self.format["id"]):
            missing = set(self.format["id"]) - set(ids)
            extra = set(ids) - set(self.format["id"])
            raise ValueError(f"id mismatch: {len(missing)} missing, {len(extra)} unexpected.")

        probs = clip_and_normalise(np.asarray(probs, dtype=np.float64), self.eps)
        pred = pd.DataFrame(probs, index=list(ids), columns=self.class_names)
        # Re-align to the official row order and column order: the scorer matches by
        # position as well as name, so never trust the order predictions came back in.
        out = pred.reindex(self.format["id"])[self.columns[1:]]
        out.index.name = "id"
        out = out.reset_index()
        self.validate(out)
        return out

    def validate(self, df: pd.DataFrame) -> None:
        if list(df.columns) != self.columns:
            raise ValueError("Column order differs from submission_format.csv.")
        if not df["id"].equals(self.format["id"]):
            raise ValueError("Row order differs from submission_format.csv.")
        values = df[self.columns[1:]].to_numpy()
        if np.isnan(values).any():
            raise ValueError("Submission contains NaN probabilities.")
        if (values < 0).any() or (values > 1).any():
            raise ValueError("Probabilities must be within [0, 1].")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Each row of probabilities must sum to 1.")

    def write(self, ids: Sequence[str], probs: np.ndarray, out_path: Path) -> Path:
        df = self.build(ids, probs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        return out_path
