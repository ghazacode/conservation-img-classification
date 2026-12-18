"""DataManager: loads the CSVs, builds labels and makes site-grouped folds."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import Config


class DataManager:
    """Owns every table the project needs: train (with folds) and test (in submission order)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.classes = cfg.classes
        self._train: pd.DataFrame | None = None

    # ------------------------------------------------------------------ train
    def load_train(self) -> pd.DataFrame:
        if self._train is not None:
            return self._train

        p = self.cfg.paths
        feats = pd.read_csv(self.cfg.resolve(p.train_features_csv))
        labels = pd.read_csv(self.cfg.resolve(p.train_labels_csv))
        # validate="one_to_one" stops a silent duplicate/missing id from corrupting the labels.
        df = feats.merge(labels, on="id", how="inner", validate="one_to_one")
        if len(df) != len(feats):
            raise ValueError(f"{len(feats) - len(df)} training images have no label row.")

        # One-hot columns -> one integer label. Every row must contain exactly one class.
        onehot = df[self.classes].to_numpy()
        if not (onehot.sum(axis=1) == 1).all():
            raise ValueError("Some label rows do not sum to exactly 1.")
        df["label_idx"] = onehot.argmax(axis=1)
        df["label"] = [self.classes[i] for i in df["label_idx"]]
        df["path"] = [str(self.cfg.resolve(self.cfg.paths.data_dir) / fp) for fp in df["filepath"]]

        df = self._assign_folds(df)
        self._train = df[["id", "path", "site", "label", "label_idx", "fold"]].reset_index(drop=True)
        return self._train

    def _assign_folds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Split by SITE, not by image.

        Test sites never appear in training, so validation must hold out whole
        sites too. Otherwise the model can score well by memorising backgrounds.
        Stratifying keeps each fold's class mix close to the full data.
        """
        sgkf = StratifiedGroupKFold(n_splits=self.cfg.split.n_folds, shuffle=True, random_state=self.cfg.seed)
        df = df.copy()
        df["fold"] = -1
        for fold, (_, val_idx) in enumerate(sgkf.split(df, df["label_idx"], groups=df["site"])):
            df.iloc[val_idx, df.columns.get_loc("fold")] = fold
        return df

    def get_fold(self, fold: int, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (train_df, val_df) for one fold of `df` (default: every training image)."""
        if not 0 <= fold < self.cfg.split.n_folds:
            raise ValueError(f"fold must be in [0, {self.cfg.split.n_folds - 1}]")
        df = self.load_train() if df is None else df
        train_df = df[df["fold"] != fold].reset_index(drop=True)
        val_df = df[df["fold"] == fold].reset_index(drop=True)
        return train_df, val_df

    def stratified_sample(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        """About `n` rows with the class mix of `df` (used by smoke runs)."""
        if n >= len(df):
            return df
        frac = n / len(df)
        out = df.groupby("label", group_keys=False).sample(frac=frac, random_state=self.cfg.seed)
        return out.reset_index(drop=True)

    def save_folds(self, path) -> None:
        """Write id/site/label/fold so the split can be inspected or reused elsewhere."""
        self.load_train()[["id", "site", "label", "fold"]].to_csv(path, index=False)

    # ------------------------------------------------------------------- test
    def load_test(self) -> pd.DataFrame:
        """Test images in the exact row order of submission_format.csv."""
        p = self.cfg.paths
        order = pd.read_csv(self.cfg.resolve(p.submission_format_csv), usecols=["id"])
        feats = pd.read_csv(self.cfg.resolve(p.test_features_csv))
        df = order.merge(feats, on="id", how="left", validate="one_to_one")
        if df["filepath"].isna().any():
            raise ValueError("Some submission ids are missing from test_features.csv.")
        df["path"] = [str(self.cfg.resolve(self.cfg.paths.data_dir) / fp) for fp in df["filepath"]]
        return df[["id", "path", "site"]]
