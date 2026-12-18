"""CropMaker: turn the best MegaDetector box into a close-up image."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from .transforms import ImagePreprocessor


def crop_box(
    img_w: int, img_h: int, box: tuple[float, float, float, float], expand: float, min_px: int
) -> tuple[int, int, int, int]:
    """Pixel crop (left, top, right, bottom) around a normalised (xc, yc, w, h) box.

    - Expanded by `expand` on each side: a little context (ground, branch) helps.
    - Made square, so the later squash-resize does not distort the animal.
    - At least `min_px` wide, and shifted (not shrunk) to stay inside the image.
    """
    xc, yc, w, h = box
    side = max(w * img_w, h * img_h) * (1.0 + 2.0 * expand)
    side = max(side, float(min_px))  # tiny boxes: keep some surroundings
    side = min(side, float(min(img_w, img_h)))  # a square crop must fit inside the frame
    cx, cy = xc * img_w, yc * img_h
    left = min(max(cx - side / 2, 0.0), max(img_w - side, 0.0))
    top = min(max(cy - side / 2, 0.0), max(img_h - side, 0.0))
    right, bottom = min(left + side, img_w), min(top + side, img_h)
    return int(round(left)), int(round(top)), int(round(right)), int(round(bottom))


class CropMaker:
    """Drop-in replacement for ImagePreprocessor: `.load(path)` returns the crop.

    Images where MegaDetector found no confident animal fall back to the full
    frame, so every image still gets a prediction from the crop model.
    """

    def __init__(self, preprocessor: ImagePreprocessor, summary: pd.DataFrame, expand: float, min_px: int):
        self.preprocessor = preprocessor
        self.expand = expand
        self.min_px = min_px
        boxed = summary[summary["has_box"] == 1]
        # id -> normalised box; ids are the file names (train_features/<id>.jpg).
        self.boxes = {
            r.id: (r.box_xc, r.box_yc, r.box_w, r.box_h) for r in boxed.itertuples(index=False)
        }

    def load(self, path: str | Path) -> Image.Image:
        img = self.preprocessor.load(path)
        box = self.boxes.get(Path(path).stem)
        if box is None:
            return img
        return img.crop(crop_box(img.width, img.height, box, self.expand, self.min_px))
