"""PredictionSources: one loader for every set of saved predictions.

A source is named on the command line and always yields two tables of calibrated
probabilities (columns `id` + the class names):

    train  honest predictions for training images (out-of-fold, or held-out fold)
    test   predictions for the test images

Source specs:
    probe:<key>              frozen-feature probe; OOF on ALL training images
    run:<model>/<run>        fine-tuned run; its fold's validation images only
    run:<model>/<run>@full   same validation predictions, but test predictions from
                             the model retrained on 100% of the training data
    stack:<name>             a level-1 stack (outputs/stack/<name>/)
    blend:<name>             a level-2 blend (outputs/blend/<name>/)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import TemperatureScaler

FULL_SUFFIX = "@full"
OOF_FILE = "oof_predictions.csv"    # written by the stacker and the blender
TEST_FILE = "test_predictions.csv"


@dataclass
class PredictionSource:
    spec: str
    train: pd.DataFrame  # id + class probabilities
    test: pd.DataFrame


def probability_frame(ids, probs: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """The common on-disk layout: one row per image, `id` then one column per class."""
    df = pd.DataFrame(np.asarray(probs), columns=classes)
    df.insert(0, "id", list(ids))
    return df


class PredictionSources:
    def __init__(self, output_dir: Path, classes: list[str]):
        self.output_dir = Path(output_dir)
        self.classes = classes

    def load(self, spec: str) -> PredictionSource:
        kind, _, name = spec.partition(":")
        if not name:
            raise ValueError(f"Source '{spec}' has no name. {self._usage()}")
        if kind == "probe":
            train, test = self._probe(name)
        elif kind == "run":
            train, test = self._run(name)
        elif kind in ("stack", "blend"):
            train, test = self._saved(kind, name)
        else:
            raise ValueError(f"Unknown source '{spec}'. {self._usage()}")
        return PredictionSource(spec, train[["id", *self.classes]], test[["id", *self.classes]])

    @staticmethod
    def _usage() -> str:
        return "Use probe:<key>, run:<model>/<run>[@full], stack:<name> or blend:<name>."

    # ----------------------------------------------------------------- kinds
    def _probe(self, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        d = self.output_dir / "probe" / key
        # The probe command for this key, e.g. "dinov2_l14_crops" -> `probe --backbone dinov2_l14 --crops`.
        command = f"probe --backbone {key.removesuffix('_crops')}" + (" --crops" if key.endswith("_crops") else "")
        if not (d / "oof_logits.npy").exists():
            raise FileNotFoundError(f"No probe results for '{key}'. Run `{command}` first.")
        if not (d / "test_logits.npy").exists():
            raise FileNotFoundError(f"Probe '{key}' has no test predictions. Re-run `{command}`.")
        # The probe's OOF temperature calibrates both its OOF and its test logits.
        t = TemperatureScaler.load(d / "temperature_oof.json")
        train = probability_frame(pd.read_csv(d / "oof_ids.csv")["id"], t.transform(np.load(d / "oof_logits.npy")), self.classes)
        test = probability_frame(pd.read_csv(d / "test_ids.csv")["id"], t.transform(np.load(d / "test_logits.npy")), self.classes)
        return train, test

    def _run(self, member: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        full = member.endswith(FULL_SUFFIX)
        member = member[: -len(FULL_SUFFIX)] if full else member
        model, _, run = member.partition("/")
        d = self.output_dir / model / run
        files = sorted(d.glob("fold*/val_predictions.csv"))
        if not files:
            raise FileNotFoundError(f"No validation predictions for run '{member}'. Train it first.")
        train = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        # @full: blend weights still come from the fold-0 validation predictions;
        # only the test predictions switch to the model trained on every image.
        sub = d / ("submission_full.csv" if full else "submission.csv")
        if not sub.exists():
            flag = " --full" if full else ""
            raise FileNotFoundError(f"{sub} missing. Run `predict --model {model} --run {run}{flag}` first.")
        return train, pd.read_csv(sub)

    def _saved(self, kind: str, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        d = self.output_dir / kind / name
        if not (d / OOF_FILE).exists() or not (d / TEST_FILE).exists():
            raise FileNotFoundError(f"{d} has no saved predictions. Run `{kind} --name {name} ...` first.")
        return pd.read_csv(d / OOF_FILE), pd.read_csv(d / TEST_FILE)
