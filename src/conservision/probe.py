"""LinearProbe: how good is a FROZEN backbone on unseen sites?

For one feature key it:
  1. picks the L2 strength by site-grouped CV inside fold 0's training part,
  2. scores fold 0's held-out sites (same split as every fine-tuned model),
  3. fits all 5 folds -> out-of-fold predictions for every training image
     (cheap here: seconds, versus hours for 5-fold fine-tuning),
  4. fits on all training images -> test predictions + a ready submission,
  5. exports the probe as the initial head for fine-tuning (LP-FT).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .calibration import TemperatureScaler
from .config import Config
from .evaluator import Evaluator
from .features import FeatureStore
from .softmax_regression import SoftmaxRegression
from .utils import clip_and_normalise, get_logger, save_json, softmax


class LinearProbe:
    """Site-aware L2 selection + fitting of a SoftmaxRegression on frozen features."""

    def __init__(self, cfg: Config, device: torch.device):
        self.pcfg = cfg.probe
        self.n_classes = len(cfg.classes)
        self.device = device
        self.logger = get_logger()

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float) -> SoftmaxRegression:
        return SoftmaxRegression(l2, self.pcfg.max_iter, self.device).fit(X, y, self.n_classes)

    def _log_loss(self, y: np.ndarray, logits: np.ndarray) -> float:
        probs = clip_and_normalise(softmax(logits))
        return float(log_loss(y, probs, labels=list(range(self.n_classes))))

    def select_l2(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, pd.DataFrame]:
        """Choose L2 by GroupKFold over SITES, so the choice rewards generalising to new sites."""
        splits = list(GroupKFold(n_splits=self.pcfg.inner_folds).split(X, y, groups))
        rows = []
        for l2 in self.pcfg.l2_grid:
            losses = [self._log_loss(y[va], self.fit(X[tr], y[tr], l2).decision_function(X[va])) for tr, va in splits]
            rows.append({"l2": l2, "inner_cv_log_loss": float(np.mean(losses))})
            self.logger.info("  l2 %.0e -> inner CV log loss %.4f", l2, rows[-1]["inner_cv_log_loss"])
        table = pd.DataFrame(rows)
        return float(table.loc[table["inner_cv_log_loss"].idxmin(), "l2"]), table


class ProbeExperiment:
    """Runs the full probe protocol for one feature key and writes outputs/probe/<key>/."""

    def __init__(self, cfg: Config, feature_root: Path, out_root: Path, device: torch.device):
        self.cfg = cfg
        self.feature_root = Path(feature_root)
        self.out_root = Path(out_root)
        self.device = device
        self.probe = LinearProbe(cfg, device)
        self.evaluator = Evaluator(cfg.classes)
        self.logger = get_logger()

    def run(self, key: str, train_df: pd.DataFrame, test_ids: list[str] | None, fold: int = 0) -> dict:
        t0 = time.time()
        store = FeatureStore(self.feature_root, key)
        meta = store.meta()
        X = store.load("train", train_df["id"].tolist())
        y = train_df["label_idx"].to_numpy()
        folds = train_df["fold"].to_numpy()
        sites = train_df["site"].to_numpy()
        out_dir = self.out_root / key
        out_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Probe '%s': %d training images x %d features", key, *X.shape)

        # 1) L2 chosen on fold 0's TRAINING sites only: fold 0's validation stays untouched.
        tr, va = folds != fold, folds == fold
        l2, l2_table = self.probe.select_l2(X[tr], y[tr], sites[tr])
        self.logger.info("Selected l2 = %.0e", l2)

        # 2) Fold 0: the same held-out sites every fine-tuned model is scored on.
        fold_model = self.probe.fit(X[tr], y[tr], l2)
        val_logits = fold_model.decision_function(X[va])
        fold_scaler = TemperatureScaler().fit(val_logits, y[va])
        fold_raw = self.evaluator.compute_metrics(softmax(val_logits), y[va])
        fold_cal = self.evaluator.compute_metrics(fold_scaler.transform(val_logits), y[va])
        preds = pd.DataFrame(fold_scaler.transform(val_logits), columns=self.cfg.classes)
        preds.insert(0, "label_idx", y[va])
        preds.insert(0, "id", train_df["id"].to_numpy()[va])
        preds.to_csv(out_dir / f"fold{fold}_val_predictions.csv", index=False)

        # 3) All folds -> out-of-fold logits for every training image (the stacker's input).
        oof = np.zeros((len(y), self.probe.n_classes), dtype=np.float32)
        for k in sorted(np.unique(folds)):
            m = folds == k
            oof[m] = self.probe.fit(X[~m], y[~m], l2).decision_function(X[m])
        oof_scaler = TemperatureScaler().fit(oof, y)
        oof_scaler.save(out_dir / "temperature_oof.json")
        oof_raw = self.evaluator.compute_metrics(softmax(oof), y)
        oof_cal = self.evaluator.compute_metrics(oof_scaler.transform(oof), y)
        np.save(out_dir / "oof_logits.npy", oof)
        train_df[["id", "label_idx", "fold", "site"]].to_csv(out_dir / "oof_ids.csv", index=False)

        # 4) All training images -> test logits (calibrated with the OOF temperature).
        if test_ids is not None:
            full_model = self.probe.fit(X, y, l2)
            test_logits = full_model.decision_function(store.load("test", test_ids))
            np.save(out_dir / "test_logits.npy", test_logits)
            pd.DataFrame({"id": test_ids}).to_csv(out_dir / "test_ids.csv", index=False)

        # 5) LP-FT head: a probe on the POOLED part of the features only, because the
        #    fine-tuned model's classifier sees exactly that vector.
        pooled_dim = int(meta.get("pooled_dim", X.shape[1]))
        if meta.get("timm_name"):
            head_model = self.probe.fit(X[tr][:, :pooled_dim], y[tr], l2)
            w, b = head_model.raw_space_weights()
            torch.save(
                {"weight": w, "bias": b, "timm_name": meta["timm_name"], "img_size": meta.get("img_size"),
                 "classes": self.cfg.classes, "feature_key": key, "fold": fold},
                out_dir / "head_init.pt",
            )

        summary = {
            "key": key, "timm_name": meta.get("timm_name"), "img_size": meta.get("img_size"),
            "n_features": int(X.shape[1]), "l2": l2, "l2_table": l2_table.to_dict("records"),
            f"fold{fold}": {"temperature": fold_scaler.temperature, "raw": fold_raw, "calibrated": fold_cal},
            "oof": {"temperature": oof_scaler.temperature, "raw": oof_raw, "calibrated": oof_cal},
            "minutes": round((time.time() - t0) / 60, 2),
        }
        save_json(summary, out_dir / "metrics.json")
        self.logger.info(
            "[probe %s] fold %d log loss %.4f (cal) | acc %.4f || 5-fold OOF %.4f (cal) | acc %.4f",
            key, fold, fold_cal["log_loss"], fold_cal["accuracy"], oof_cal["log_loss"], oof_cal["accuracy"],
        )
        return summary

    def report(self, fold: int = 0) -> pd.DataFrame:
        """One row per probed feature key, best first."""
        from .utils import load_json

        rows = []
        for path in sorted(self.out_root.glob("*/metrics.json")):
            m = load_json(path)
            f = m.get(f"fold{fold}")
            if not f:
                continue
            rows.append({
                "key": m["key"], "backbone": m["timm_name"], "img_size": m["img_size"], "n_features": m["n_features"],
                "l2": m["l2"], f"fold{fold}_log_loss": f["calibrated"]["log_loss"],
                f"fold{fold}_accuracy": f["calibrated"]["accuracy"],
                "oof_log_loss": m["oof"]["calibrated"]["log_loss"], "oof_accuracy": m["oof"]["calibrated"]["accuracy"],
                **{f"recall_{c}": f["calibrated"]["per_class"][c]["recall"] for c in self.cfg.classes},
            })
        if not rows:
            raise FileNotFoundError(f"No probe results under {self.out_root}. Run `probe` first.")
        return pd.DataFrame(rows).sort_values(f"fold{fold}_log_loss").reset_index(drop=True)
