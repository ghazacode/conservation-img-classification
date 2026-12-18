"""MegaDetector: find animals once per image.

MegaDetector is a public camera-trap object detector (classes: animal, person,
vehicle). It does not know our species; we use it for two things:
  1. "Is there an animal at all?": max animal confidence is a direct blank signal.
  2. "Where is it?": the best box becomes a close-up crop for the classifier.

Detection runs on the PREPROCESSED image (info bar already cut off), so box
coordinates match exactly what CropMaker later crops.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .config import Config
from .transforms import ImagePreprocessor
from .utils import get_logger, save_json

SUMMARY_COLUMNS = [
    "id", "max_animal_conf", "n_animals", "max_person_conf", "max_vehicle_conf",
    "box_xc", "box_yc", "box_w", "box_h", "box_area", "has_box",
]


class MegaDetectorRunner:
    """Batched MegaDetector v6 inference with chunked, resumable output."""

    def __init__(self, cfg: Config, device: torch.device, out_dir: Path):
        self.cfg = cfg
        self.dcfg = cfg.detection
        self.device = device
        self.out_dir = Path(out_dir)
        self.preprocessor = ImagePreprocessor(cfg.preprocess.crop_bottom_ratio)
        self.logger = get_logger()
        self.model = None

    @property
    def weights_path(self) -> Path:
        return self.cfg.root / "weights" / self.dcfg.weights

    def _ensure_weights(self) -> Path:
        path = self.weights_path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            self.logger.info("Downloading MegaDetector weights to %s ...", path)
            tmp = path.with_suffix(".part")
            torch.hub.download_url_to_file(self.dcfg.weights_url, str(tmp), progress=True)
            tmp.replace(path)  # only a complete download gets the real name
        return path

    def _load_model(self):
        from ultralytics import YOLO

        self.model = YOLO(str(self._ensure_weights()))
        self.logger.info("MegaDetector classes: %s", self.model.names)

    def _detect(self, ids: list[str], paths: list[str]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=8) as pool:  # JPEG decoding in parallel
            imgs = list(pool.map(self.preprocessor.load, paths))
        results = self.model.predict(
            source=imgs, imgsz=self.dcfg.imgsz, conf=self.dcfg.conf, batch=len(imgs),
            device="cpu" if self.device.type == "cpu" else self.device.index,
            half=self.device.type == "cuda", verbose=False,
        )
        rows = []
        for img_id, r in zip(ids, results):
            for (xc, yc, w, h), conf, cls in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                rows.append({
                    "id": img_id, "category": self.model.names[int(cls)], "conf": round(conf, 5),
                    "xc": round(xc, 5), "yc": round(yc, 5), "w": round(w, 5), "h": round(h, 5),
                })
        return rows

    def run(self, items: pd.DataFrame) -> pd.DataFrame:
        """items: columns id, path. Writes detections.csv and summary.csv; returns the summary."""
        parts_dir = self.out_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        n = len(items)
        chunk = self.dcfg.chunk_size
        for start in range(0, n, chunk):
            part = parts_dir / f"part_{start // chunk:04d}.csv"
            if part.exists():
                continue  # finished in an earlier (interrupted) run
            if self.model is None:
                self._load_model()
            sub = items.iloc[start : start + chunk]
            rows = []
            batch = self.dcfg.batch_size
            for b in range(0, len(sub), batch):
                bsub = sub.iloc[b : b + batch]
                rows += self._detect(bsub["id"].tolist(), bsub["path"].tolist())
            cols = ["id", "category", "conf", "xc", "yc", "w", "h"]
            pd.DataFrame(rows, columns=cols).to_csv(part, index=False)
            self.logger.info("Detected %d / %d images", min(start + chunk, n), n)

        det = pd.concat([pd.read_csv(p) for p in sorted(parts_dir.glob("part_*.csv"))], ignore_index=True)
        det = det[det["id"].isin(set(items["id"]))]
        det.to_csv(self.out_dir / "detections.csv", index=False)
        summary = DetectionSummary.summarise(det, items["id"].tolist(), self.dcfg.crop_conf)
        summary.to_csv(self.out_dir / "summary.csv", index=False)
        self.logger.info("Saved %s (%d boxes) and summary.csv", self.out_dir / "detections.csv", len(det))
        return summary


class DetectionSummary:
    """Per-image detector signals (the inputs CropMaker and the stacker use)."""

    @staticmethod
    def summarise(det: pd.DataFrame, ids: list[str], crop_conf: float) -> pd.DataFrame:
        out = pd.DataFrame({"id": ids})
        animals = det[det["category"].str.contains("animal", case=False)]

        def max_conf(df: pd.DataFrame, name: str) -> pd.Series:
            return df.groupby("id")["conf"].max().rename(name)

        out = out.merge(max_conf(animals, "max_animal_conf"), on="id", how="left")
        out = out.merge(
            animals[animals["conf"] >= crop_conf].groupby("id").size().rename("n_animals"), on="id", how="left"
        )
        out = out.merge(max_conf(det[det["category"].str.contains("person", case=False)], "max_person_conf"),
                        on="id", how="left")
        out = out.merge(max_conf(det[det["category"].str.contains("vehicle", case=False)], "max_vehicle_conf"),
                        on="id", how="left")

        # The single most confident animal box per image = the crop candidate.
        best = animals.sort_values("conf", ascending=False).drop_duplicates("id")
        best = best.rename(columns={"xc": "box_xc", "yc": "box_yc", "w": "box_w", "h": "box_h", "conf": "best_conf"})
        out = out.merge(best[["id", "box_xc", "box_yc", "box_w", "box_h", "best_conf"]], on="id", how="left")
        out[["max_animal_conf", "max_person_conf", "max_vehicle_conf"]] = out[
            ["max_animal_conf", "max_person_conf", "max_vehicle_conf"]].fillna(0.0)
        out["n_animals"] = out["n_animals"].fillna(0).astype(int)
        out["has_box"] = (out["best_conf"].fillna(0.0) >= crop_conf).astype(int)
        # Boxes below the crop threshold are not used as crops.
        out.loc[out["has_box"] == 0, ["box_xc", "box_yc", "box_w", "box_h"]] = np.nan
        out["box_area"] = (out["box_w"] * out["box_h"]).fillna(0.0)
        return out[SUMMARY_COLUMNS]

    @staticmethod
    def load(out_dir: Path) -> pd.DataFrame:
        path = Path(out_dir) / "summary.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `detect` first.")
        return pd.read_csv(path)

    @staticmethod
    def report(summary: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path) -> dict:
        """How useful is the detector here? Blank-vs-animal AUC + hit rate per class."""
        df = train_df[["id", "label"]].merge(summary, on="id", how="inner")
        is_animal = (df["label"] != "blank").astype(int)
        auc = float(roc_auc_score(is_animal, df["max_animal_conf"]))
        rows = []
        for label, g in df.groupby("label"):
            row = {"label": label, "n": len(g)}
            for t in (0.1, 0.2, 0.5):
                # For blank this is the FALSE alarm rate; for animals it is the hit rate.
                row[f"rate_conf>={t}"] = float((g["max_animal_conf"] >= t).mean())
            row["median_box_area"] = float(g.loc[g["has_box"] == 1, "box_area"].median()) if g["has_box"].any() else 0.0
            rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(Path(out_dir) / "report_per_class.csv", index=False)
        result = {"blank_vs_animal_auc": auc, "n_images": int(len(df))}
        save_json(result, Path(out_dir) / "report.json")
        return {**result, "per_class": table}
