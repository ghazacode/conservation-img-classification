"""MegaDetector summary (per-image signals) and the square close-up crops built from it."""

import pandas as pd
import pytest
from PIL import Image

from conservision.crops import CropMaker, crop_box
from conservision.detection import DetectionSummary
from conservision.transforms import ImagePreprocessor


def _detections():
    return pd.DataFrame([
        {"id": "a", "category": "animal", "conf": 0.9, "xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.1},
        {"id": "a", "category": "animal", "conf": 0.3, "xc": 0.1, "yc": 0.1, "w": 0.05, "h": 0.05},
        {"id": "b", "category": "animal", "conf": 0.1, "xc": 0.5, "yc": 0.5, "w": 0.3, "h": 0.3},
        {"id": "b", "category": "person", "conf": 0.6, "xc": 0.5, "yc": 0.5, "w": 0.3, "h": 0.3},
    ])


def test_detection_summary_picks_the_best_box_above_the_crop_threshold():
    s = DetectionSummary.summarise(_detections(), ["a", "b", "c"], crop_conf=0.2).set_index("id")
    assert s.loc["a", "max_animal_conf"] == 0.9 and s.loc["a", "n_animals"] == 2 and s.loc["a", "has_box"] == 1
    assert s.loc["a", "box_w"] == pytest.approx(0.2)
    assert s.loc["a", "box_area"] == pytest.approx(0.2 * 0.1)
    assert s.loc["b", "has_box"] == 0 and s.loc["b", "max_person_conf"] == 0.6  # 0.1 < crop_conf
    assert s.loc["c", "max_animal_conf"] == 0.0 and s.loc["c", "has_box"] == 0  # nothing detected


def test_detection_report_scores_blank_vs_animal(tmp_path):
    summary = DetectionSummary.summarise(_detections(), ["a", "b", "c"], crop_conf=0.2)
    train = pd.DataFrame({"id": ["a", "b", "c"], "label": ["leopard", "bird", "blank"]})
    rep = DetectionSummary.report(summary, train, tmp_path)
    assert rep["blank_vs_animal_auc"] == pytest.approx(1.0)  # both animals score above the blank
    assert (tmp_path / "report_per_class.csv").exists()


def test_crop_box_is_square_inside_the_image_and_at_least_min_size():
    for box in [(0.5, 0.5, 0.2, 0.1), (0.02, 0.98, 0.01, 0.01), (0.5, 0.5, 1.0, 1.0)]:
        left, top, right, bottom = crop_box(640, 324, box, expand=0.2, min_px=64)
        assert 0 <= left < right <= 640 and 0 <= top < bottom <= 324
        assert abs((right - left) - (bottom - top)) <= 1  # square
        assert (right - left) >= 63
    left, top, right, bottom = crop_box(640, 324, (0.5, 0.5, 0.1, 0.1), expand=0.2, min_px=64)
    assert (right - left) == pytest.approx(0.1 * 640 * 1.4, abs=1)  # 20% context on each side


def test_crop_maker_falls_back_to_the_full_frame(tmp_path):
    for name in ("a", "c"):
        Image.new("RGB", (640, 360), "gray").save(tmp_path / f"{name}.jpg")
    summary = DetectionSummary.summarise(_detections(), ["a", "c"], crop_conf=0.2)
    maker = CropMaker(ImagePreprocessor(0.10), summary, expand=0.2, min_px=64)
    assert maker.load(tmp_path / "a.jpg").size[0] < 640  # cropped around the animal
    assert maker.load(tmp_path / "c.jpg").size == (640, 324)  # no box: full frame (info bar removed)
