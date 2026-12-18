"""FeatureStore: frozen-backbone features on disk, one folder per feature key."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import load_json, save_json


class FeatureStore:
    """outputs/features/<key>/{train,test}.npy + {train,test}_ids.csv + meta.json.

    Features are stored as float16 (half the disk/RAM) and returned as float32.
    The ids file fixes the row order, so features can never be misaligned with labels.
    """

    SPLITS = ("train", "test")

    def __init__(self, root: Path, key: str):
        self.key = key
        self.dir = Path(root) / key

    def _paths(self, split: str) -> tuple[Path, Path]:
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {self.SPLITS}")
        return self.dir / f"{split}.npy", self.dir / f"{split}_ids.csv"

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    def meta(self) -> dict:
        return load_json(self.meta_path) if self.meta_path.exists() else {}

    def has(self, split: str, ids: list[str], meta: dict) -> bool:
        """True when this split was already extracted with the same ids and settings."""
        feats, ids_path = self._paths(split)
        if not (feats.exists() and ids_path.exists() and self.meta_path.exists()):
            return False
        stored = self.meta()
        same_settings = all(stored.get(k) == v for k, v in meta.items())
        return same_settings and pd.read_csv(ids_path)["id"].tolist() == list(ids)

    def save(self, split: str, feats: np.ndarray, ids: list[str], meta: dict) -> None:
        if len(feats) != len(ids):
            raise ValueError("features and ids have different lengths.")
        self.dir.mkdir(parents=True, exist_ok=True)
        feats_path, ids_path = self._paths(split)
        np.save(feats_path, feats.astype(np.float16))
        pd.DataFrame({"id": ids}).to_csv(ids_path, index=False)
        save_json({**self.meta(), **meta, f"n_{split}": len(ids)}, self.meta_path)

    def load(self, split: str, ids: list[str] | None = None) -> np.ndarray:
        """Features as float32. If `ids` is given, rows are returned in that order."""
        feats_path, ids_path = self._paths(split)
        if not feats_path.exists():
            raise FileNotFoundError(f"No {split} features for '{self.key}'. Run `extract-features` first.")
        feats = np.load(feats_path).astype(np.float32)
        if ids is None:
            return feats
        stored = pd.read_csv(ids_path)["id"].tolist()
        index = {i: n for n, i in enumerate(stored)}
        missing = [i for i in ids if i not in index]
        if missing:
            raise KeyError(f"{len(missing)} ids missing from '{self.key}' {split} features (e.g. {missing[:3]}).")
        return feats[[index[i] for i in ids]]
