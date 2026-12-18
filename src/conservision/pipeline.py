"""ExperimentPipeline: ties data, models, evaluation, calibration and submission together.

Output layout (in the order the final model is built):

    outputs/
      detections/                    MegaDetector boxes (detections.csv) + per-image summary.csv
      features/<key>/                frozen-backbone features: train.npy, test.npy, *_ids.csv, meta.json
      probe/<key>/                   probe metrics, OOF + test logits, head_init.pt (LP-FT), submission.csv
      probe_results.csv              table written by `probe-report`
      stack/<name>/                  level-1 stacker: metrics, OOF + test predictions, submission.csv
      vit/<run>/experiment.yaml      the settings this run changed vs config.yaml
      vit/<run>/fold0/               best.pt, history.csv, metrics.json, temperature.json, val_predictions.csv, ...
      vit/<run>/submission.csv       test predictions of the fold-0 model
      vit/<run>/full/                the run retrained on 100% of the training data
      vit/<run>/submission_full.csv  its test predictions
      blend/<name>/                  level-2 blend: metrics, OOF + test predictions, submission.csv
      experiments.csv                one row per trained fold (the experiment diary)
      folds.csv                      the site-grouped split
    outputs/smoke/                   the same layout for `--smoke` runs
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .blending import BlendExperiment, blend_verdict
from .calibration import TemperatureScaler
from .config import Config
from .crops import CropMaker
from .data import DataManager
from .detection import DetectionSummary, MegaDetectorRunner
from .evaluator import Evaluator
from .features import FeatureExtractor, FeatureStore
from .models import MODEL_REGISTRY, BaseClassifier
from .probe import ProbeExperiment
from .sources import probability_frame
from .stacking import StackingEnsembler
from .submission import SubmissionWriter
from .transforms import ImagePreprocessor, ImageTransformFactory, save_augmentation_preview
from .utils import clip_and_normalise, get_logger, load_json, save_json, seed_everything, softmax

FULL_DIR = "full"  # vit/<run>/full/: the run retrained on every training image


class ExperimentPipeline:
    # Smoke mode: ONE small stratified sample of training images (and the first few test
    # images) is used by every command, so each step finds the outputs of the steps
    # before it and the whole chain runs in minutes.
    SMOKE_TRAIN_IMAGES = 480
    SMOKE_TEST_IMAGES = 48

    def __init__(self, cfg: Config, device: str | int = 0):
        self.cfg = cfg
        self.logger = get_logger()
        self._device_arg = device
        self._device: torch.device | None = None
        self.data = DataManager(cfg)
        self.evaluator = Evaluator(cfg.classes)
        seed_everything(cfg.seed)

    @property
    def device(self) -> torch.device:
        # Resolved lazily: `preview-aug` and the reports need no GPU.
        if self._device is None:
            from .utils import resolve_device

            self._device = resolve_device(self._device_arg, self.logger)
        return self._device

    # ---------------------------------------------------------------- helpers
    def model_run_dir(self, model: str, run: str | None = None) -> Path:
        return self.cfg.output_dir / model / (run or self.cfg.run_name)

    def run_dir(self, model: str, fold: int, run: str | None = None) -> Path:
        return self.model_run_dir(model, run) / f"fold{fold}"

    def _classifier(self, model: str, run_dir: Path, fold: int) -> BaseClassifier:
        if model not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{model}'. Choose from {list(MODEL_REGISTRY)}.")
        return MODEL_REGISTRY[model](self.cfg, self.device, run_dir, fold)

    def train_items(self) -> pd.DataFrame:
        """Every training image (with its fold); the smoke sample in smoke mode."""
        train = self.data.load_train()
        if self.cfg.smoke:
            train = self.data.stratified_sample(train, self.SMOKE_TRAIN_IMAGES)
        return train

    def test_items(self) -> pd.DataFrame:
        """Every test image in submission order; the first few in smoke mode."""
        test = self.data.load_test()
        return test.head(self.SMOKE_TEST_IMAGES).reset_index(drop=True) if self.cfg.smoke else test

    def _write_predictions(self, ids: list[str], probs: np.ndarray, out: Path) -> Path:
        """A validated competition submission; in smoke mode (a few test images) a plain predictions file."""
        if self.cfg.smoke:
            out.parent.mkdir(parents=True, exist_ok=True)
            probability_frame(ids, clip_and_normalise(probs), self.cfg.classes).to_csv(out, index=False)
            return out
        writer = SubmissionWriter(self.cfg.resolve(self.cfg.paths.submission_format_csv), self.cfg.classes)
        return writer.write(ids, probs, out)

    def _fold_temperature(self, model: str, fold: int) -> TemperatureScaler:
        path = self.run_dir(model, fold) / "temperature.json"
        if path.exists():
            return TemperatureScaler.load(path)
        self.logger.warning("No %s; using T=1.", path)
        return TemperatureScaler()

    def _save_experiment_snapshot(self, model: str) -> None:
        """Record which settings this run changed, so `--run <name>` can rebuild it later."""
        out = self.model_run_dir(model) / "experiment.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            yaml.safe_dump({"run_name": self.cfg.run_name, **self.cfg.overrides}, fh, sort_keys=False)

    def _log_experiment(self, model: str, fold: int, clf: BaseClassifier, metrics: dict, minutes: float) -> None:
        """Append one row per trained fold to outputs/experiments.csv (the experiment diary)."""
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "run": self.cfg.run_name,
            "fold": fold,
            "smoke": self.cfg.smoke,
            "n_val": metrics["raw"]["n_samples"],
            "best_epoch": clf.best_epoch,
            "train_minutes": round(minutes, 1),
            "log_loss_raw": round(metrics["raw"]["log_loss"], 5),
            "log_loss_calibrated": round(metrics["calibrated"]["log_loss"], 5),
            "accuracy": round(metrics["calibrated"]["accuracy"], 5),
            "temperature": round(metrics["temperature"], 4),
            "changes": yaml.safe_dump(self.cfg.overrides, default_flow_style=True, width=10_000).strip()
            if self.cfg.overrides else "baseline",
        }
        path = self.cfg.output_dir / "experiments.csv"
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)

    # ===================================================== 1. MegaDetector
    def detect(self) -> pd.DataFrame:
        """MegaDetector over every train + test image (resumable)."""
        train, test = self.train_items(), self.test_items()
        items = pd.concat([train[["id", "path"]], test[["id", "path"]]], ignore_index=True)
        runner = MegaDetectorRunner(self.cfg, self.device, self.cfg.output_dir / "detections")
        return runner.run(items)

    def detect_report(self) -> dict:
        out_dir = self.cfg.output_dir / "detections"
        summary = DetectionSummary.load(out_dir)
        rep = DetectionSummary.report(summary, self.train_items(), out_dir)
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
            print(f"\nMegaDetector on {rep['n_images']} training images")
            print(f"Blank-vs-animal ROC-AUC of max animal confidence: {rep['blank_vs_animal_auc']:.4f}")
            print("(1.0 = perfect separation; 0.5 = no signal)\n")
            print("Share of images with an animal box above each confidence")
            print("(for 'blank' this is the FALSE alarm rate, for animals the hit rate):\n")
            print(rep["per_class"].to_string(index=False))
            print(f"\nSaved to {out_dir}")
        return rep

    # ========================================== 2. frozen features + probes
    @staticmethod
    def feature_key(backbone: str, crops: bool) -> str:
        return f"{backbone}_crops" if crops else backbone

    def _crop_maker(self) -> CropMaker:
        d = self.cfg.detection
        summary = DetectionSummary.load(self.cfg.output_dir / "detections")
        return CropMaker(ImagePreprocessor(self.cfg.preprocess.crop_bottom_ratio), summary, d.crop_expand, d.min_crop_px)

    def backbones(self, names: list[str] | None) -> list[str]:
        available = list(self.cfg.features.backbones)
        names = names or available
        unknown = set(names) - set(available)
        if unknown:
            raise ValueError(f"Unknown backbone(s) {sorted(unknown)}. Defined in config.yaml: {available}")
        return names

    def extract_features(self, backbone: str, crops: bool = False) -> FeatureStore:
        """Run one frozen backbone over every train and test image (once; later calls skip)."""
        spec = self.cfg.features.backbones[backbone]
        key = self.feature_key(backbone, crops)
        store = FeatureStore(self.cfg.output_dir / "features", key)
        loader_obj = self._crop_maker() if crops else ImagePreprocessor(self.cfg.preprocess.crop_bottom_ratio)
        meta = {
            "timm_name": spec.timm_name, "img_size": spec.img_size,
            "tta": self.cfg.features.tta, "crops": crops, "crop_bottom_ratio": self.cfg.preprocess.crop_bottom_ratio,
        }
        if crops:
            d = self.cfg.detection
            meta.update(crop_conf=d.crop_conf, crop_expand=d.crop_expand, min_crop_px=d.min_crop_px)

        extractor = None
        for split, df in (("train", self.train_items()), ("test", self.test_items())):
            ids = df["id"].tolist()
            if store.has(split, ids, meta):
                self.logger.info("[%s] %s features already extracted, skipping", key, split)
                continue
            if extractor is None:  # load the backbone only when there is work to do
                extractor = FeatureExtractor(
                    spec, self.cfg.augment, self.device, self.cfg.features.num_workers, self.cfg.features.tta
                )
            self.logger.info("[%s] extracting %s features for %d images ...", key, split, len(ids))
            t0 = time.time()
            feats = extractor.extract(df["path"].tolist(), loader_obj)
            store.save(split, feats, ids, {
                **meta, "pooled_dim": extractor.pooled_dim, "dim": int(feats.shape[1]),
                f"minutes_{split}": round((time.time() - t0) / 60, 2),
            })
            self.logger.info("[%s] %s: %s saved in %.1f min", key, split, feats.shape, (time.time() - t0) / 60)
        if extractor is not None:
            del extractor
            torch.cuda.empty_cache()
        return store

    def run_probe(self, backbone: str, crops: bool = False, fold: int = 0) -> dict:
        """Linear probe on stored features -> fold-0 score, 5-fold OOF, test logits, LP-FT head."""
        key = self.feature_key(backbone, crops)
        test = self.test_items()
        exp = ProbeExperiment(self.cfg, self.cfg.output_dir / "features", self.cfg.output_dir / "probe", self.device)
        summary = exp.run(key, self.train_items(), test["id"].tolist(), fold)
        # A probe is a complete model: write its calibrated test predictions too.
        d = self.cfg.output_dir / "probe" / key
        probs = TemperatureScaler.load(d / "temperature_oof.json").transform(np.load(d / "test_logits.npy"))
        self._write_predictions(test["id"].tolist(), probs, d / "submission.csv")
        return summary

    def probe_report(self, fold: int = 0) -> pd.DataFrame:
        exp = ProbeExperiment(self.cfg, self.cfg.output_dir / "features", self.cfg.output_dir / "probe", torch.device("cpu"))
        table = exp.report(fold)
        out = self.cfg.output_dir / "probe_results.csv"
        table.to_csv(out, index=False)
        cols = ["key", "img_size", "n_features", f"fold{fold}_log_loss", f"fold{fold}_accuracy", "oof_log_loss", "oof_accuracy"]
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
            print(f"\nFrozen-feature probes (fold {fold} = held-out sites, OOF = all 5 folds; lower log loss is better)\n")
            print(table[cols].to_string(index=False))
            recall_cols = [c for c in table.columns if c.startswith("recall_")]
            print(f"\nPer-class recall (fold {fold}):\n")
            print(table[["key", *recall_cols]].rename(columns=lambda c: c.replace("recall_", "")).to_string(index=False))
            print(f"\nSaved to {out}")
        return table

    # ===================================================== 3. level-1 stack
    def stack(self, sources: list[str], name: str) -> dict:
        """Fit + score the stacker on the given sources, save its predictions (+ submission)."""
        ens = StackingEnsembler(self.cfg, self.cfg.output_dir, self.device)
        res = ens.run(sources, self.train_items(), self.test_items()["id"].tolist(), name,
                      write_submission=not self.cfg.smoke)
        print(f"\nStacker '{name}' on {res['n_images']} images from {res['n_sites']} sites (site-grouped CV)\n")
        for spec, ll in sorted(res["single_source_log_loss"].items(), key=lambda kv: kv[1]):
            print(f"  single source {spec:<40} log loss {ll:.4f}")
        print(f"  STACK{'':<43} log loss {res['stack']['log_loss']:.4f} | accuracy {res['stack']['accuracy']:.4f}")
        verdict = "worth using" if res["gain_vs_best_single"] >= 0.02 else "NOT worth it (gain < 0.02)"
        print(f"\nGain vs best single source: {res['gain_vs_best_single']:.4f} -> {verdict}")
        if "submission" in res:
            print(f"Submission: {res['submission']}")
        print(f"Predictions saved: use it as level 1 with `blend --sources stack:{name} ...`")
        return res

    # ======================================================= 4. fine-tuning
    def train(self, model: str, fold: int = 0) -> dict:
        """Fine-tune on every fold except `fold`, select the best epoch on `fold`'s unseen sites."""
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self.data.save_folds(self.cfg.output_dir / "folds.csv")
        self._save_experiment_snapshot(model)
        seed_everything(self.cfg.seed + fold)
        train_df, val_df = self.data.get_fold(fold, self.train_items())
        self.logger.info(
            "===== %s | run %s | fold %d | train %d | val %d =====",
            model, self.cfg.run_name, fold, len(train_df), len(val_df),
        )
        clf = self._classifier(model, self.run_dir(model, fold), fold)
        t0 = time.time()
        clf.fit(train_df, val_df)
        minutes = (time.time() - t0) / 60
        metrics = self._evaluate_fold(clf, val_df, model, fold)
        self._log_experiment(model, fold, clf, metrics, minutes)
        return metrics

    def _evaluate_fold(self, clf: BaseClassifier, val_df: pd.DataFrame, model: str, fold: int) -> dict:
        """Score the held-out sites, fit temperature scaling, save metrics/plots/predictions."""
        run_dir = self.run_dir(model, fold)
        logits = clf.predict_logits(val_df)  # with TTA if enabled
        labels = val_df["label_idx"].to_numpy()
        np.save(run_dir / "val_logits.npy", logits)

        raw = self.evaluator.compute_metrics(softmax(logits), labels)
        # Calibrate on the validation fold. The temperature is saved and reused at test time.
        scaler = TemperatureScaler().fit(logits, labels)
        scaler.save(run_dir / "temperature.json")
        cal_probs = scaler.transform(logits)
        cal = self.evaluator.compute_metrics(cal_probs, labels)

        preds = pd.DataFrame(cal_probs, columns=self.cfg.classes)
        preds.insert(0, "label_idx", labels)
        preds.insert(0, "id", val_df["id"].to_numpy())
        preds.to_csv(run_dir / "val_predictions.csv", index=False)
        self.evaluator.plot_confusion_matrix(
            cal_probs, labels, run_dir / "confusion_matrix.png",
            f"{model} / {self.cfg.run_name} | fold {fold} | held-out sites",
        )

        metrics = {
            "model": model, "run": self.cfg.run_name, "fold": fold, "best_epoch": clf.best_epoch,
            "temperature": scaler.temperature, "raw": raw, "calibrated": cal,
        }
        save_json(metrics, run_dir / "metrics.json")
        self.logger.info(
            "[%s/%s fold %d] log loss raw %.4f -> calibrated %.4f (T=%.3f) | accuracy %.4f",
            model, self.cfg.run_name, fold, raw["log_loss"], cal["log_loss"], scaler.temperature, cal["accuracy"],
        )
        return metrics

    def predict(self, model: str, fold: int = 0, full: bool = False) -> Path:
        """Test predictions of a trained run -> vit/<run>/submission.csv (or submission_full.csv)."""
        if full:
            return self._predict_full(model)
        clf = self._classifier(model, self.run_dir(model, fold), fold)
        if not clf.is_trained():
            raise FileNotFoundError(
                f"No checkpoint at {clf.checkpoint_path}. Train fold {fold} of run '{self.cfg.run_name}' first."
            )
        clf.load()
        scaler = self._fold_temperature(model, fold)
        test_df = self.test_items()
        self.logger.info("Predicting %d test images with %s/%s fold %d (T=%.3f)",
                         len(test_df), model, self.cfg.run_name, fold, scaler.temperature)
        probs = scaler.transform(clf.predict_logits(test_df))
        out = self._write_predictions(test_df["id"].tolist(), probs, self.model_run_dir(model) / "submission.csv")
        self.logger.info("Submission written: %s (blend source: run:%s/%s)", out, model, self.cfg.run_name)
        return out

    # --------------------------------------------- 100% of the training data
    def full_training_epochs(self, model: str) -> int:
        """The 100%-data run trains as many epochs as the fold-0 run needed to peak."""
        metrics = self.run_dir(model, 0) / "metrics.json"
        if not metrics.exists():
            raise FileNotFoundError(
                f"{metrics} not found. Train fold 0 of run '{self.cfg.run_name}' first: "
                "the 100%-data run reuses its best epoch count and its calibration."
            )
        best = load_json(metrics).get("best_epoch")
        if not best:
            raise ValueError(f"{metrics} has no best_epoch.")
        return int(best)

    def train_full(self, model: str) -> Path:
        """Retrain a finished run on ALL training images (148 sites instead of ~120).

        No validation set is left, so the run stops after the fold-0 best epoch, on the
        same learning-rate schedule. Blend weights and the temperature still come from
        the fold-0 run; only the test predictions come from this model.
        """
        epochs = self.full_training_epochs(model)
        train_df = self.train_items()
        seed_everything(self.cfg.seed)
        clf = self._classifier(model, self.model_run_dir(model) / FULL_DIR, -1)
        self.logger.info(
            "===== %s | run %s | 100%% of the training data | %d images, %d sites | %d epochs =====",
            model, self.cfg.run_name, len(train_df), train_df["site"].nunique(), epochs,
        )
        t0 = time.time()
        clf.fit(train_df, None, stop_after=epochs)
        summary = {
            "model": model, "run": self.cfg.run_name, "epochs": epochs, "n_images": len(train_df),
            "n_sites": int(train_df["site"].nunique()), "minutes": round((time.time() - t0) / 60, 1),
        }
        save_json(summary, clf.run_dir / "train_full.json")
        self.logger.info("100%%-data model saved: %s. Next: predict --run %s --full",
                         clf.checkpoint_path, self.cfg.run_name)
        return clf.checkpoint_path

    def _predict_full(self, model: str) -> Path:
        clf = self._classifier(model, self.model_run_dir(model) / FULL_DIR, -1)
        if not clf.is_trained():
            raise FileNotFoundError(
                f"No checkpoint at {clf.checkpoint_path}. Run `train --run {self.cfg.run_name} --full` first."
            )
        clf.load()
        # Calibration: the fold-0 temperature (no held-out images are left to fit a new one).
        scaler = self._fold_temperature(model, 0)
        test_df = self.test_items()
        self.logger.info("Predicting %d test images with the 100%%-data %s/%s model (T=%.3f)",
                         len(test_df), model, self.cfg.run_name, scaler.temperature)
        probs = scaler.transform(clf.predict_logits(test_df))
        out = self._write_predictions(test_df["id"].tolist(), probs, self.model_run_dir(model) / "submission_full.csv")
        self.logger.info("Submission written: %s (blend source: run:%s/%s@full)", out, model, self.cfg.run_name)
        return out

    # ===================================================== 5. level-2 blend
    def blend(self, sources: list[str], name: str, vs: str | None = None) -> dict:
        """Weighted geometric mean of a level-1 stack and fine-tuned runs."""
        res = BlendExperiment(self.cfg, self.cfg.output_dir).run(
            sources, self.train_items(), self.test_items()["id"].tolist(), name, vs,
            write_submission=not self.cfg.smoke,
        )
        b = self.cfg.blend
        print(f"\nBlend '{name}' on {res['n_images']} images from {res['n_sites']} sites (site-grouped CV)\n")
        for spec, ll in sorted(res["single_source_log_loss"].items(), key=lambda kv: kv[1]):
            print(f"  single source {spec:<40} log loss {ll:.4f}")
        print(f"  BLEND{'':<43} log loss {res['cv_log_loss']:.4f} | accuracy {res['cv_accuracy']:.4f}")
        weights = ", ".join(f"{spec} {w:.2f}" for spec, w in res["weights"].items())
        print(f"\n  weights: {weights} | temperature {res['temperature']:.3f}")
        print(f"\nReference: {res['reference']} (compared on {res['n_compared']} images)")
        print(blend_verdict(res, b))
        if "submission" in res:
            print(f"Submission: {res['submission']}")
        return res

    # ============================================================ utilities
    def preview_augmentations(self, n_rows: int = 6) -> Path:
        """Save a grid of augmented samples so the transforms can be checked by eye."""
        df = self.data.load_train()
        sample = df.groupby("label").sample(1, random_state=self.cfg.seed).head(n_rows)
        factory = ImageTransformFactory(self.cfg.augment, self.cfg.vit.img_size)
        out = save_augmentation_preview(
            sample["path"].tolist(), sample["label"].tolist(),
            ImagePreprocessor(self.cfg.preprocess.crop_bottom_ratio), factory,
            self.cfg.output_dir / "aug_preview.png",
        )
        self.logger.info("Augmentation preview saved: %s", out)
        return out
