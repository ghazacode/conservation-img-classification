"""Labels, site-grouped folds and test order.

The `toy_*` tests run anywhere (fake competition from conftest.py); the others check
the real competition CSVs and are skipped when they are not in the project folder.
"""

import pandas as pd
import pytest

from conservision.data import DataManager


# --------------------------------------------------------- fake competition
def test_toy_labels_come_from_the_one_hot_columns(toy_cfg):
    df = DataManager(toy_cfg).load_train()
    labels = pd.read_csv(toy_cfg.resolve("train_labels.csv")).set_index("id")
    expected = labels.loc[df["id"], toy_cfg.classes].to_numpy().argmax(axis=1)
    assert (df["label_idx"].to_numpy() == expected).all()
    assert (df["label"] == df["label_idx"].map(lambda i: toy_cfg.classes[i])).all()


def test_toy_folds_hold_out_whole_sites(toy_cfg):
    dm = DataManager(toy_cfg)
    for fold in range(toy_cfg.split.n_folds):
        train_df, val_df = dm.get_fold(fold)
        assert set(train_df["site"]).isdisjoint(val_df["site"]), f"site leakage in fold {fold}"
        assert len(train_df) + len(val_df) == len(dm.load_train())


def test_toy_test_rows_follow_the_submission_format_order(toy_cfg):
    fmt = pd.read_csv(toy_cfg.resolve("submission_format.csv"))
    assert DataManager(toy_cfg).load_test()["id"].tolist() == fmt["id"].tolist()


def test_toy_stratified_sample_keeps_every_class(toy_cfg):
    dm = DataManager(toy_cfg)
    df = dm.load_train()
    sample = dm.stratified_sample(df, 120)
    assert abs(len(sample) - 120) <= len(toy_cfg.classes)  # rounding per class
    assert set(sample["label"]) == set(df["label"])
    assert dm.stratified_sample(df, 10_000) is df  # asking for more than there is returns everything


def test_toy_missing_label_rows_are_an_error(toy_cfg):
    labels = pd.read_csv(toy_cfg.resolve("train_labels.csv"))
    labels.iloc[:-1].to_csv(toy_cfg.resolve("train_labels.csv"), index=False)
    with pytest.raises(ValueError, match="no label"):
        DataManager(toy_cfg).load_train()


# ------------------------------------------------------ real competition data
@pytest.fixture(scope="module")
def dm(cfg):
    if not cfg.resolve(cfg.paths.train_labels_csv).exists():
        pytest.skip("competition CSVs not present")
    return DataManager(cfg)


def test_labels_are_single_class_and_in_config_order(dm, cfg):
    df = dm.load_train()
    assert df["label_idx"].between(0, len(cfg.classes) - 1).all()
    assert (df["label"] == df["label_idx"].map(lambda i: cfg.classes[i])).all()


def test_every_image_gets_exactly_one_fold(dm, cfg):
    df = dm.load_train()
    assert set(df["fold"]) == set(range(cfg.split.n_folds))
    assert df["id"].is_unique


def test_no_site_is_shared_between_train_and_val(dm, cfg):
    for fold in range(cfg.split.n_folds):
        train_df, val_df = dm.get_fold(fold)
        assert set(train_df["site"]).isdisjoint(val_df["site"]), f"site leakage in fold {fold}"


def test_every_class_appears_in_every_val_fold(dm, cfg):
    for fold in range(cfg.split.n_folds):
        _, val_df = dm.get_fold(fold)
        assert set(val_df["label"]) == set(cfg.classes)


def test_test_rows_follow_submission_format_order(dm, cfg):
    fmt = pd.read_csv(cfg.resolve(cfg.paths.submission_format_csv), usecols=["id"])
    assert dm.load_test()["id"].tolist() == fmt["id"].tolist()
