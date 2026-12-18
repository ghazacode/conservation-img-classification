"""The two-level ensemble: prediction sources, the level-1 stacker and the level-2 blend."""

import numpy as np
import pandas as pd
import pytest
import torch

from conservision.blending import (
    BlendExperiment,
    LogLinearBlender,
    blend_verdict,
    site_bootstrap_win_rate,
    site_splits,
)
from conservision.detection import SUMMARY_COLUMNS
from conservision.sources import PredictionSources
from conservision.stacking import StackingEnsembler

CPU = torch.device("cpu")


# ------------------------------------------------------------------ helpers
def _toy_train(n: int = 240, n_sites: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": [f"id{i}" for i in range(n)], "label_idx": rng.integers(0, 8, n),
        "site": [f"S{i % n_sites}" for i in range(n)], "fold": [i % 5 for i in range(n)],
    })


def _probs_frame(ids, probs, classes) -> pd.DataFrame:
    df = pd.DataFrame(probs, columns=classes)
    df.insert(0, "id", list(ids))
    return df


def _write_probe(root, key: str, ids, test_ids, oof_logits, test_logits) -> None:
    """The files `probe` writes to outputs/probe/<key>/."""
    d = root / "probe" / key
    d.mkdir(parents=True)
    np.save(d / "oof_logits.npy", np.asarray(oof_logits, dtype=np.float32))
    pd.DataFrame({"id": list(ids)}).to_csv(d / "oof_ids.csv", index=False)
    np.save(d / "test_logits.npy", np.asarray(test_logits, dtype=np.float32))
    pd.DataFrame({"id": list(test_ids)}).to_csv(d / "test_ids.csv", index=False)
    (d / "temperature_oof.json").write_text('{"temperature": 1.0}')


def _log_softmax(z: np.ndarray) -> np.ndarray:
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


# ------------------------------------------------------------------ sources
def test_stack_predictions_load_back_as_a_source(tmp_path, cfg):
    rng = np.random.default_rng(1)
    train, test_ids = _toy_train(), [f"t{i}" for i in range(5)]
    _write_probe(tmp_path, "toy", train["id"], test_ids, rng.normal(size=(240, 8)), rng.normal(size=(5, 8)))
    res = StackingEnsembler(cfg, tmp_path, CPU).run(["probe:toy"], train, test_ids, "s1", write_submission=False)
    assert res["n_images"] == 240 and res["n_sites"] == 12

    src = PredictionSources(tmp_path, cfg.classes).load("stack:s1")
    assert sorted(src.train["id"]) == sorted(train["id"])
    assert src.test["id"].tolist() == test_ids
    np.testing.assert_allclose(src.train[cfg.classes].sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(src.test[cfg.classes].sum(axis=1), 1.0, atol=1e-5)


def test_run_source_with_full_suffix_reads_the_100_percent_predictions(tmp_path, cfg):
    classes = cfg.classes
    d = tmp_path / "vit" / "r1"
    (d / "fold0").mkdir(parents=True)
    rng = np.random.default_rng(2)
    val = _probs_frame(["a", "b"], rng.dirichlet(np.ones(8), 2), classes)
    val.insert(1, "label_idx", [0, 1])
    val.to_csv(d / "fold0" / "val_predictions.csv", index=False)
    fold_sub = _probs_frame(["t0"], rng.dirichlet(np.ones(8), 1), classes)
    full_sub = _probs_frame(["t0"], rng.dirichlet(np.ones(8), 1), classes)
    fold_sub.to_csv(d / "submission.csv", index=False)
    full_sub.to_csv(d / "submission_full.csv", index=False)

    sources = PredictionSources(tmp_path, classes)
    np.testing.assert_allclose(sources.load("run:vit/r1").test[classes], fold_sub[classes])
    full = sources.load("run:vit/r1@full")
    np.testing.assert_allclose(full.test[classes], full_sub[classes])
    assert full.train["id"].tolist() == ["a", "b"]  # blend weights still come from fold 0


def test_unknown_source_spec_is_rejected(tmp_path, cfg):
    with pytest.raises(ValueError):
        PredictionSources(tmp_path, cfg.classes).load("bogus:x")


# ------------------------------------------------------------------ stacker
def test_stacker_scores_only_on_sites_it_was_not_fitted_on(tmp_path, cfg):
    """A source that only recognises the camera SITE has no real signal for new sites.

    Here every site has one label, and the source's logits are a random per-site
    "fingerprint". Site-grouped CV (what the stacker uses) shows it is useless; a
    split that shares sites between fit and score (each image its own "site")
    makes it look excellent. That gap is the leak the grouping prevents.
    """
    rng = np.random.default_rng(0)
    site = np.repeat(np.arange(16), 30)
    train = pd.DataFrame({
        "id": [f"id{i}" for i in range(len(site))], "label_idx": site % 8,
        "site": [f"S{s}" for s in site], "fold": site % 5,
    })
    fingerprint = rng.normal(0, 3, (16, 8))[site] + rng.normal(0, 0.1, (len(site), 8))
    test_ids = ["t0", "t1"]
    _write_probe(tmp_path, "site_only", train["id"], test_ids, fingerprint, rng.normal(size=(2, 8)))

    stacker = StackingEnsembler(cfg, tmp_path, CPU)
    honest = stacker.run(["probe:site_only"], train, test_ids, "honest", write_submission=False)
    leaky = stacker.run(["probe:site_only"], train.assign(site=train["id"]), test_ids, "leaky", write_submission=False)
    assert honest["stack"]["log_loss"] > 1.5  # about chance level (ln 8 = 2.08) on unseen sites
    assert leaky["stack"]["log_loss"] < 0.5 * honest["stack"]["log_loss"]


def test_stacker_uses_megadetector_numbers_when_given_det(tmp_path, cfg):
    """A probe that cannot tell blank from animal, plus detector confidences that can."""
    rng = np.random.default_rng(3)
    train = _toy_train(n=400, n_sites=20)
    blank = cfg.classes.index("blank")
    is_animal = (train["label_idx"] != blank).to_numpy()
    test_ids = [f"t{i}" for i in range(4)]
    _write_probe(tmp_path, "noise", train["id"], test_ids, rng.normal(size=(400, 8)), rng.normal(size=(4, 8)))

    ids = [*train["id"], *test_ids]
    conf = np.concatenate([np.where(is_animal, 0.9, 0.02) + rng.normal(0, 0.02, 400), np.full(4, 0.5)])
    summary = pd.DataFrame({"id": ids, "max_animal_conf": conf, "n_animals": (conf > 0.2).astype(int),
                            "max_person_conf": 0.0, "max_vehicle_conf": 0.0, "box_xc": 0.5, "box_yc": 0.5,
                            "box_w": 0.1, "box_h": 0.1, "best_conf": conf, "has_box": (conf > 0.2).astype(int),
                            "box_area": 0.01})
    (tmp_path / "detections").mkdir()
    summary[SUMMARY_COLUMNS].to_csv(tmp_path / "detections" / "summary.csv", index=False)

    stacker = StackingEnsembler(cfg, tmp_path, CPU)
    without = stacker.run(["probe:noise"], train, test_ids, "a", write_submission=False)["stack"]["log_loss"]
    with_det = stacker.run(["probe:noise", "det"], train, test_ids, "b", write_submission=False)["stack"]["log_loss"]
    assert with_det < without - 0.1


# ------------------------------------------------------------------ blender
def test_log_linear_blender_recovers_planted_weights():
    rng = np.random.default_rng(3)
    n, c = 20000, 8
    log_pa, log_pb = _log_softmax(rng.normal(0, 2, (n, c))), _log_softmax(rng.normal(0, 2, (n, c)))
    p = np.exp(_log_softmax(0.7 * log_pa + 0.3 * log_pb))
    y = (p.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)  # labels drawn from the planted blend

    blender = LogLinearBlender().fit(np.stack([log_pa, log_pb]), y)
    assert blender.weights is not None
    np.testing.assert_allclose(blender.weights, [0.7, 0.3], atol=0.05)
    assert blender.temperature == pytest.approx(1.0, abs=0.08)
    np.testing.assert_allclose(blender.predict(np.stack([log_pa, log_pb])).sum(axis=1), 1.0, atol=1e-6)


def test_site_splits_never_put_a_site_on_both_sides():
    sites = np.array([f"S{i % 7}" for i in range(140)])
    splits = site_splits(sites, 5)
    assert len(splits) == 5
    for tr, va in splits:
        assert not set(sites[tr]) & set(sites[va])
    assert len(site_splits(np.array(["A", "B", "C"] * 4), 5)) == 3  # never more folds than sites


def test_site_bootstrap_win_rate_extremes():
    rng = np.random.default_rng(4)
    sites = np.repeat([f"S{i}" for i in range(20)], 10)
    ref = rng.uniform(0.5, 1.5, len(sites))
    assert site_bootstrap_win_rate(ref - 0.1, ref, sites, n_boot=200) == 1.0  # better on every image
    assert site_bootstrap_win_rate(ref + 0.1, ref, sites, n_boot=200) == 0.0  # worse on every image


def test_blend_experiment_end_to_end(tmp_path, cfg):
    classes = cfg.classes
    rng = np.random.default_rng(5)
    train, test_ids = _toy_train(n=300, n_sites=15), [f"t{i}" for i in range(4)]
    y = train["label_idx"].to_numpy()
    good = np.full((300, 8), 0.02)
    good[np.arange(300), y] = 0.86  # an informative source
    noise = rng.dirichlet(np.ones(8), 300)  # an uninformative one
    for name, probs in (("good", good), ("noise", noise)):
        d = tmp_path / "stack" / name
        d.mkdir(parents=True)
        _probs_frame(train["id"], probs, classes).to_csv(d / "oof_predictions.csv", index=False)
        _probs_frame(test_ids, rng.dirichlet(np.ones(8), 4), classes).to_csv(d / "test_predictions.csv", index=False)

    exp = BlendExperiment(cfg, tmp_path)
    res = exp.run(["stack:good", "stack:noise"], train, test_ids, "b1", write_submission=False)
    assert res["n_images"] == 300 and res["n_sites"] == 15
    assert res["weights"]["stack:good"] > 0.8
    assert res["cv_log_loss"] < res["single_source_log_loss"]["stack:noise"]
    assert res["reference"] == "stack:good"  # default reference = the best single source
    assert {"gain_vs_reference", "win_rate", "worth_submitting"} <= set(res)
    out = tmp_path / "blend" / "b1"
    for f in ("metrics.json", "oof_predictions.csv", "test_predictions.csv"):
        assert (out / f).exists(), f

    # A finished blend is itself a source, and can be the reference the next blend must beat.
    assert sorted(PredictionSources(tmp_path, classes).load("blend:b1").train["id"]) == sorted(train["id"])
    res2 = exp.run(["stack:good", "stack:noise"], train, test_ids, "b2", vs="blend:b1", write_submission=False)
    assert res2["reference"] == "blend:b1"
    # Same sources -> same validation predictions as b1 (like h2, whose 100%-data models reuse the
    # fold-0 predictions of f2b): the gain is 0 by construction and must not be read as a verdict.
    assert res2["same_as_reference"] and not res["same_as_reference"]


def _blend_result(**overrides) -> dict:
    res = {"sources": ["stack:a", "run:vit/x"], "gain_vs_reference": 0.03, "win_rate": 0.9,
           "worth_submitting": True, "same_as_reference": False}
    return {**res, **overrides}


def test_blend_verdict_reports_a_clear_win(cfg):
    assert "WORTH SUBMITTING" in blend_verdict(_blend_result(), cfg.blend)


def test_blend_verdict_reports_a_blend_that_does_not_beat_its_reference(cfg):
    line = blend_verdict(_blend_result(gain_vs_reference=0.001, win_rate=0.55, worth_submitting=False), cfg.blend)
    assert "not worth a submission" in line and "0.0010" in line


def test_blend_verdict_does_not_judge_a_blend_identical_to_its_reference_on_validation(cfg):
    res = _blend_result(sources=["stack:a", "run:vit/x@full"], gain_vs_reference=0.0, win_rate=0.045,
                        worth_submitting=False, same_as_reference=True)
    line = blend_verdict(res, cfg.blend).lower()
    assert "worth" not in line
    assert "same validation predictions" in line and "100%-data" in line and "leaderboard" in line
