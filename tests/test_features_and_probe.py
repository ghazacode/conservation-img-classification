"""Frozen-feature store, the softmax-regression probe and the LP-FT head it exports."""

import numpy as np
import pandas as pd
import pytest
import torch

from conservision.features import FeatureStore
from conservision.probe import ProbeExperiment
from conservision.softmax_regression import SoftmaxRegression


# ------------------------------------------------------------ feature store
def test_feature_store_round_trip_and_reorder(tmp_path):
    store = FeatureStore(tmp_path, "toy")
    feats = np.arange(12, dtype=np.float32).reshape(4, 3)
    store.save("train", feats, ["a", "b", "c", "d"], {"img_size": 224})
    assert store.has("train", ["a", "b", "c", "d"], {"img_size": 224})
    assert not store.has("train", ["a", "b", "c", "d"], {"img_size": 448})  # settings changed -> extract again
    assert not store.has("train", ["a", "b", "c"], {"img_size": 224})  # different images -> extract again
    np.testing.assert_allclose(store.load("train", ["c", "a"]), feats[[2, 0]])
    with pytest.raises(KeyError):
        store.load("train", ["zzz"])


# ------------------------------------------------------- softmax regression
def test_softmax_regression_learns_separable_classes():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 5, size=(3, 10))
    y = rng.integers(0, 3, 600)
    X = centres[y] + rng.normal(0, 1, size=(600, 10))
    model = SoftmaxRegression(l2=1e-3, max_iter=200).fit(X, y, 3)
    assert (model.decision_function(X).argmax(1) == y).mean() > 0.95


def test_raw_space_weights_match_the_standardised_logits():
    rng = np.random.default_rng(1)
    X = rng.normal(3, 2, size=(200, 6)).astype(np.float32)
    y = rng.integers(0, 4, 200)
    model = SoftmaxRegression(l2=1e-2, max_iter=100).fit(X, y, 4)
    w, b = model.raw_space_weights()
    raw_logits = X @ w.numpy().T + b.numpy()  # what a fine-tuned model's linear head computes
    np.testing.assert_allclose(raw_logits, model.decision_function(X), atol=1e-3)


# -------------------------------------------------------------------- probe
def test_probe_writes_oof_and_test_logits_and_an_lpft_head(tmp_path, cfg):
    rng = np.random.default_rng(0)
    n, dim, pooled_dim = 400, 24, 16
    site = rng.integers(0, 20, n)
    train = pd.DataFrame({
        "id": [f"id{i}" for i in range(n)], "label_idx": rng.integers(0, 8, n),
        "site": [f"S{s}" for s in site], "fold": site % 5,  # whole sites per fold, as in the real split
    })
    X = rng.normal(0, 3, (8, dim))[train["label_idx"]] + rng.normal(0, 1, (n, dim))
    test_ids = [f"t{i}" for i in range(10)]
    store = FeatureStore(tmp_path / "features", "toy")
    store.save("train", X, train["id"].tolist(), {"timm_name": cfg.vit.backbone, "img_size": 224, "pooled_dim": pooled_dim})
    store.save("test", rng.normal(size=(10, dim)), test_ids, {})

    exp = ProbeExperiment(cfg, tmp_path / "features", tmp_path / "probe", torch.device("cpu"))
    summary = exp.run("toy", train, test_ids)
    out = tmp_path / "probe" / "toy"
    assert summary["oof"]["calibrated"]["accuracy"] > 0.9
    assert np.load(out / "oof_logits.npy").shape == (n, 8)  # every training image, predicted out-of-fold
    assert np.load(out / "test_logits.npy").shape == (10, 8)
    assert (out / "temperature_oof.json").exists()

    # LP-FT: the head sees only the pooled part of the features, like the fine-tuned model's classifier.
    head = torch.load(out / "head_init.pt")
    assert tuple(head["weight"].shape) == (8, pooled_dim) and tuple(head["bias"].shape) == (8,)
    assert head["timm_name"] == cfg.vit.backbone and head["classes"] == cfg.classes

    table = exp.report()
    assert table["key"].tolist() == ["toy"]
