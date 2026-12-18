"""Shared fixtures: the project config, and a tiny fake competition for pipeline tests.

The fake competition means the test suite needs neither the competition data nor a GPU.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conservision.config import Config  # noqa: E402

CONFIG = ROOT / "configs" / "config.yaml"

TOY_TRAIN_IMAGES = 600
TOY_TEST_IMAGES = 60


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The real config.yaml. Read-only: tests that change settings load their own copy."""
    return Config.load(CONFIG)


@pytest.fixture
def toy_cfg(tmp_path) -> Config:
    """config.yaml pointed at a fake competition in tmp_path (same CSV layout as the real one).

    600 training images from 30 sites, 60 test images from 5 other sites. The image
    files themselves do not exist: these tests never open an image.
    """
    cfg = Config.load(CONFIG)
    cfg.root = tmp_path  # every relative path in the config now resolves inside tmp_path
    classes = cfg.classes
    rng = np.random.default_rng(0)

    train_ids = [f"ZJ{i:06d}" for i in range(TOY_TRAIN_IMAGES)]
    pd.DataFrame({
        "id": train_ids,
        "filepath": [f"train_features/{i}.jpg" for i in train_ids],
        "site": [f"S{s:04d}" for s in rng.integers(0, 30, TOY_TRAIN_IMAGES)],
    }).to_csv(tmp_path / "train_features.csv", index=False)
    labels = pd.DataFrame(np.eye(len(classes))[rng.integers(0, len(classes), TOY_TRAIN_IMAGES)], columns=classes)
    labels.insert(0, "id", train_ids)
    labels.to_csv(tmp_path / "train_labels.csv", index=False)

    test_ids = [f"ZJ{i:06d}" for i in range(TOY_TRAIN_IMAGES, TOY_TRAIN_IMAGES + TOY_TEST_IMAGES)]
    test = pd.DataFrame({
        "id": test_ids,
        "filepath": [f"test_features/{i}.jpg" for i in test_ids],
        "site": [f"S{1000 + i % 5:04d}" for i in range(TOY_TEST_IMAGES)],
    })
    # test_features.csv is in a different row order than submission_format.csv, as can happen for real.
    test.sample(frac=1.0, random_state=1).to_csv(tmp_path / "test_features.csv", index=False)
    fmt = pd.DataFrame(np.full((TOY_TEST_IMAGES, len(classes)), 1 / len(classes)), columns=classes)
    fmt.insert(0, "id", test_ids)
    fmt.to_csv(tmp_path / "submission_format.csv", index=False)
    return cfg
