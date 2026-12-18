"""StackingEnsembler: level 1 of the ensemble, a small honest model over every signal.

Sources (given as strings on the command line, see sources.py):
    probe:<key>        frozen-feature probe; out-of-fold predictions on ALL training images
    run:<model>/<run>  fine-tuned run; predictions on its fold's validation images only
    det                MegaDetector summary (max animal confidence, box size, ...)

The stacker is an L2-regularised softmax regression on
[log-probs of every source, detector numbers]. It is scored with site-grouped
cross-validation, so it is never evaluated on sites it was fitted on.

The stacker also saves its out-of-fold and test predictions, so a stack
can be "level 1" of a two-level ensemble (`blend --sources stack:<name> ...`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .calibration import TemperatureScaler
from .config import Config
from .detection import DetectionSummary
from .evaluator import Evaluator
from .softmax_regression import SoftmaxRegression
from .sources import OOF_FILE, TEST_FILE, PredictionSources, probability_frame
from .submission import SubmissionWriter
from .utils import clip_and_normalise, get_logger, save_json, softmax

DET_FEATURES = ["max_animal_conf", "n_animals", "max_person_conf", "box_area", "has_box"]


class StackingEnsembler:
    def __init__(self, cfg: Config, output_dir: Path, device: torch.device):
        self.cfg = cfg
        self.classes = cfg.classes
        self.output_dir = Path(output_dir)
        self.device = device
        self.evaluator = Evaluator(cfg.classes)
        self.logger = get_logger()

    # ---------------------------------------------------------------- sources
    def _load_sources(self, specs: list[str]) -> tuple[list[tuple[str, pd.DataFrame, pd.DataFrame]], pd.DataFrame | None]:
        loader = PredictionSources(self.output_dir, self.classes)
        prob_sources, det = [], None
        for spec in specs:
            if spec == "det":
                det = DetectionSummary.load(self.output_dir / "detections")
            else:
                src = loader.load(spec)
                prob_sources.append((spec, src.train, src.test))
        if not prob_sources:
            raise ValueError("The stacker needs at least one probability source (probe:, run:, stack: or blend:).")
        return prob_sources, det

    # --------------------------------------------------------------- features
    def _meta_features(self, ids: list[str], prob_sources, det, split: str) -> np.ndarray:
        """[log p of every source | detector numbers] for the given ids, in order."""
        blocks = []
        for _, train, test in prob_sources:
            df = (train if split == "train" else test).set_index("id").loc[ids, self.classes]
            blocks.append(np.log(clip_and_normalise(df.to_numpy())))
        if det is not None:
            d = det.set_index("id").loc[ids, DET_FEATURES].astype(float).copy()
            d["n_animals"] = d["n_animals"].clip(upper=5)
            blocks.append(d.to_numpy())
        return np.concatenate(blocks, axis=1).astype(np.float32)

    # -------------------------------------------------------------------- run
    def run(self, specs: list[str], train_df: pd.DataFrame, test_ids: list[str], name: str, write_submission: bool) -> dict:
        prob_sources, det = self._load_sources(specs)

        # Training rows = images every source has an honest (out-of-sample) prediction for.
        common = set(train_df["id"])
        for _, train, _ in prob_sources:
            common &= set(train["id"])
        if det is not None:
            common &= set(det["id"])
        rows = train_df[train_df["id"].isin(common)].reset_index(drop=True)
        ids, y, sites = rows["id"].tolist(), rows["label_idx"].to_numpy(), rows["site"].to_numpy()
        X = self._meta_features(ids, prob_sources, det, "train")
        n_sites = len(np.unique(sites))
        n_splits = min(self.cfg.stack.cv_folds, n_sites)
        self.logger.info("Stacker '%s': %d images from %d sites, %d meta-features", name, len(ids), n_sites, X.shape[1])

        # Site-grouped CV: choose L2 and produce out-of-fold stacker predictions.
        splits = list(GroupKFold(n_splits=n_splits).split(X, y, sites))
        n_classes = len(self.classes)

        def oof_for(l2: float) -> np.ndarray:
            oof = np.zeros((len(y), n_classes), dtype=np.float32)
            for tr, va in splits:
                oof[va] = SoftmaxRegression(l2, 300, self.device).fit(X[tr], y[tr], n_classes).decision_function(X[va])
            return oof

        table = []
        best_l2, best_ll, best_oof = None, float("inf"), None
        for l2 in self.cfg.stack.l2_grid:
            oof = oof_for(l2)
            ll = float(log_loss(y, clip_and_normalise(softmax(oof)), labels=list(range(n_classes))))
            table.append({"l2": l2, "cv_log_loss": ll})
            if ll < best_ll:
                best_l2, best_ll, best_oof = l2, ll, oof
        scaler = TemperatureScaler().fit(best_oof, y)
        stack_metrics = self.evaluator.compute_metrics(scaler.transform(best_oof), y)

        # The same rows scored by every single source: the baseline the stack has to beat.
        singles = {
            spec: self.evaluator.compute_metrics(
                clip_and_normalise(train.set_index("id").loc[ids, self.classes].to_numpy()), y
            )["log_loss"]
            for spec, train, _ in prob_sources
        }
        best_single = min(singles.values())

        out_dir = self.output_dir / "stack" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "name": name, "sources": specs, "n_images": len(ids), "n_sites": int(n_sites), "l2": best_l2,
            "l2_table": table, "temperature": scaler.temperature, "stack": stack_metrics,
            "single_source_log_loss": singles, "gain_vs_best_single": best_single - stack_metrics["log_loss"],
        }

        # Keep the honest out-of-fold predictions and the test predictions, so this
        # stack can be level 1 of a blend. The final model is fitted on every row.
        probability_frame(ids, scaler.transform(best_oof), self.classes).to_csv(out_dir / OOF_FILE, index=False)
        final = SoftmaxRegression(best_l2, 300, self.device).fit(X, y, n_classes)
        test_probs = scaler.transform(final.decision_function(self._meta_features(test_ids, prob_sources, det, "test")))
        probability_frame(test_ids, test_probs, self.classes).to_csv(out_dir / TEST_FILE, index=False)

        if write_submission:
            out = out_dir / "submission.csv"
            SubmissionWriter(self.cfg.resolve(self.cfg.paths.submission_format_csv), self.classes).write(
                test_ids, test_probs, out
            )
            result["submission"] = str(out)
        save_json(result, out_dir / "metrics.json")
        return result
