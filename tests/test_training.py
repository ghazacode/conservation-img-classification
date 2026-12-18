"""Fine-tuning mechanics: layer-wise LR decay, partial freezing, LP-FT head, EMA and 100%-data mode.

A tiny randomly initialised ViT stands in for DINOv2 ViT-L, so these run on a CPU in seconds.
"""

import logging
import re
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from torch.utils.data import DataLoader, TensorDataset

from conservision.config import Config, TimmConfig
from conservision.models import TimmClassifier
from conservision.pipeline import ExperimentPipeline
from conservision.trainer import Trainer, count_layers, layer_depth

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config.yaml"
EXP = ROOT / "configs" / "experiments"
TINY = "vit_tiny_patch16_224"  # 12 blocks, 192-dim features
CPU = torch.device("cpu")


def _tiny_vit() -> torch.nn.Module:
    torch.manual_seed(0)
    return timm.create_model(TINY, pretrained=False, num_classes=8, img_size=32)


def _head(model) -> torch.nn.Linear:
    head = model.get_classifier()
    assert isinstance(head, torch.nn.Linear)
    return head


def _trainer(model=None, **settings) -> Trainer:
    return Trainer(model or _tiny_vit(), TimmConfig(**settings), CPU, 8, on_improve=lambda row, m: None)


# ----------------------------------------------------- layer-wise LR decay
def test_layer_depth_orders_vit_parameters():
    assert layer_depth("cls_token", 12) == 0
    assert layer_depth("reg_token", 24) == 0  # DINOv2 "registers" sit with the embeddings
    assert layer_depth("patch_embed.proj.weight", 12) == 0
    assert layer_depth("blocks.0.attn.qkv.weight", 12) == 1
    assert layer_depth("blocks.11.mlp.fc2.weight", 12) == 12
    assert layer_depth("norm.weight", 12) == 13
    assert layer_depth("head.weight", 12) == 13


def test_layer_decay_gives_earlier_blocks_a_smaller_lr():
    trainer = _trainer(lr=1e-4, layer_decay=0.8, head_lr_mult=5.0, ema_decay=0.0)
    groups = trainer._param_groups()
    lr = {g["name"]: g["lr"] for g in groups}
    assert lr["body_d0_decay"] == pytest.approx(1e-4 * 0.8**13)  # patch embedding
    assert lr["body_d12_decay"] == pytest.approx(1e-4 * 0.8)  # last block
    assert lr["head_d13_decay"] == pytest.approx(1e-4 * 5.0)  # new classifier head
    assert sum(len(g["params"]) for g in groups) == len(list(trainer.model.parameters()))
    assert all(g["weight_decay"] == 0.0 for g in groups if g["name"].endswith("nodecay"))  # biases, norms


def test_without_layer_decay_every_body_group_gets_the_base_lr():
    trainer = _trainer(lr=1e-4, layer_decay=1.0, head_lr_mult=3.0, ema_decay=0.0)
    for g in trainer._param_groups():
        assert g["lr"] == pytest.approx(1e-4 * (3.0 if g["name"].startswith("head") else 1.0))


# --------------------------------------------------------- partial freezing
def _classifier(tmp_path, **vit_settings) -> TimmClassifier:
    cfg = Config.load(CONFIG)
    cfg.paths.output_dir = str(tmp_path)
    for key, value in {"backbone": TINY, "pretrained": False, **vit_settings}.items():
        setattr(cfg.vit, key, value)
    return TimmClassifier(cfg, CPU, tmp_path / "run", 0)


def test_freeze_blocks_freezes_only_the_early_layers(tmp_path):
    model = _tiny_vit()
    _classifier(tmp_path, freeze_blocks=2)._freeze(model)
    n = count_layers(model)
    for name, p in model.named_parameters():
        assert p.requires_grad == (layer_depth(name, n) > 2), name


def test_frozen_parameters_are_left_out_of_the_optimiser(tmp_path):
    model = _tiny_vit()
    _classifier(tmp_path, freeze_blocks=10)._freeze(model)
    groups = _trainer(model, ema_decay=0.0)._param_groups()
    optimised = {id(p) for g in groups for p in g["params"]}
    assert optimised == {id(p) for p in model.parameters() if p.requires_grad}
    depths = {int(re.findall(r"_d(\d+)_", g["name"])[0]) for g in groups}
    assert depths == {11, 12, 13}  # the last two blocks, then the final norm + head


# ------------------------------------------------------------------- LP-FT
def _save_head(tmp_path, timm_name: str, classes) -> tuple[torch.Tensor, torch.Tensor]:
    d = tmp_path / "probe" / "toy"
    d.mkdir(parents=True)
    w, b = torch.randn(8, 192), torch.randn(8)
    torch.save({"weight": w, "bias": b, "timm_name": timm_name, "classes": classes}, d / "head_init.pt")
    return w, b


def test_lpft_copies_the_probe_into_the_classifier_head(tmp_path):
    clf = _classifier(tmp_path, head_init="probe:toy")
    w, b = _save_head(tmp_path, TINY, clf.classes)
    model = _tiny_vit()
    clf._init_head_from_probe(model)
    assert torch.equal(_head(model).weight, w) and torch.equal(_head(model).bias, b)


def test_lpft_refuses_a_probe_fitted_on_another_backbone(tmp_path):
    clf = _classifier(tmp_path, head_init="probe:toy")
    _save_head(tmp_path, "some_other_backbone", clf.classes)
    with pytest.raises(ValueError, match="backbone"):
        clf._init_head_from_probe(_tiny_vit())


# --------------------------------------------------------------------- EMA
def test_ema_weights_are_the_ones_validated_and_saved():
    with_ema = _trainer(ema_decay=0.999)
    assert with_ema.ema is not None and with_ema.eval_model is with_ema.ema.module
    without = _trainer(ema_decay=0.0)
    assert without.ema is None and without.eval_model is without.model


# ------------------------------------------------------- 100%-data training
def test_trainer_without_validation_trains_fixed_epochs_and_saves_once():
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(16, 3, 32, 32), torch.randint(0, 8, (16,)))
    saved = []
    cfg = TimmConfig(epochs=3, warmup_epochs=0, batch_size=4, accum_steps=1, lr=1e-3, ema_decay=0.0)
    trainer = Trainer(_tiny_vit(), cfg, CPU, 8, on_improve=lambda row, m: saved.append(row["epoch"]))
    history = trainer.fit(DataLoader(data, batch_size=4), None, stop_after=2)
    assert [r["epoch"] for r in history] == [1, 2]
    assert saved == [2]  # one checkpoint, after the last epoch
    assert np.isnan(history[-1]["val_log_loss"])
    assert history[-1]["lr"] > 0  # the schedule is still sized for 3 epochs, as in the fold-0 run


def _log_messages(caplog, run) -> list[str]:
    # The project logger does not propagate to the root logger, so attach pytest's handler directly.
    logger = logging.getLogger("conservision")
    logger.addHandler(caplog.handler)
    try:
        run()
    finally:
        logger.removeHandler(caplog.handler)
    return [r.getMessage() for r in caplog.records]


def test_training_without_validation_logs_no_nan_scores(caplog):
    data = TensorDataset(torch.randn(8, 3, 32, 32), torch.randint(0, 8, (8,)))
    trainer = _trainer(epochs=1, warmup_epochs=0, batch_size=4, accum_steps=1, ema_decay=0.0)
    messages = _log_messages(caplog, lambda: trainer.fit(DataLoader(data, batch_size=4), None))
    epoch_lines = [m for m in messages if m.startswith("epoch ")]
    assert epoch_lines, messages
    assert all("nan" not in m and "no validation" in m for m in epoch_lines), epoch_lines


def test_loading_a_100_percent_model_logs_no_nan_score(tmp_path, caplog):
    clf = _classifier(tmp_path, img_size=32, grad_checkpointing=False)
    model = clf._create_model(TINY, pretrained=False, img_size=32)
    torch.save({"state_dict": model.state_dict(), "backbone": TINY, "img_size": 32, "classes": clf.classes,
                "epoch": 2, "val_log_loss": float("nan")}, clf.checkpoint_path)
    loaded = [m for m in _log_messages(caplog, clf.load) if m.startswith("Loaded ")]
    assert len(loaded) == 1 and "nan" not in loaded[0] and "no validation" in loaded[0], loaded


def test_full_training_needs_a_finished_fold0_run(tmp_path):
    cfg = Config.load(CONFIG, EXP / "f_dinov2_l14_448.yaml")
    cfg.paths.output_dir = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        ExperimentPipeline(cfg, device="cpu").train_full("vit")


def test_full_training_reuses_the_fold0_best_epoch(tmp_path):
    cfg = Config.load(CONFIG, EXP / "f_dinov2_l14_448.yaml")
    cfg.paths.output_dir = str(tmp_path)
    d = tmp_path / "vit" / "f_dinov2_l14_448" / "fold0"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text('{"best_epoch": 4}')
    assert ExperimentPipeline(cfg, device="cpu").full_training_epochs("vit") == 4
