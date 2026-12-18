"""config.yaml and the two experiment files that define the fine-tuned models of the final blend."""

from pathlib import Path

import pytest

from conservision.config import Config, deep_merge

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config.yaml"
EXP = ROOT / "configs" / "experiments"
EXPERIMENTS = sorted(EXP.glob("*.yaml"))


def test_deep_merge_overrides_only_the_given_keys():
    base = {"a": 1, "b": {"x": 1, "y": 2}}
    assert deep_merge(base, {"b": {"y": 3}}) == {"a": 1, "b": {"x": 1, "y": 3}}
    assert base["b"]["y"] == 2  # the base dict is not modified


def test_the_repo_ships_the_two_fine_tuned_models_of_the_final_blend():
    assert [p.stem for p in EXPERIMENTS] == ["f_dinov2_l14_448", "f_dinov2_l14_crops"]


@pytest.mark.parametrize("exp", EXPERIMENTS, ids=lambda p: p.stem)
def test_every_experiment_file_loads_and_names_its_run(exp):
    cfg = Config.load(CONFIG, exp)
    assert cfg.run_name == exp.stem
    assert "description" not in cfg.overrides  # a free-text note, not a setting


def test_base_config_defines_the_frozen_backbones_of_the_final_model(cfg):
    specs = cfg.features.backbones
    assert set(specs) == {"dinov2_l14", "dinov2_l14_448"}
    assert (specs["dinov2_l14"].img_size, specs["dinov2_l14_448"].img_size) == (224, 448)
    # Probes and fine-tuned models share one backbone, so a probe can initialise a head (LP-FT).
    assert {s.timm_name for s in specs.values()} == {cfg.vit.backbone}
    assert cfg.detection.weights.endswith(".pt")
    assert cfg.blend.min_gain == pytest.approx(0.02) and cfg.blend.min_win_rate == pytest.approx(0.8)


def test_base_vit_section_is_the_shared_fine_tuning_recipe(cfg):
    v = cfg.vit
    assert (v.freeze_blocks, v.epochs, v.patience, v.batch_size, v.accum_steps) == (16, 6, 2, 8, 4)
    assert v.ema_decay == pytest.approx(0.999) and v.layer_decay == pytest.approx(0.85)
    assert v.head_init == "" and not v.use_crops and not v.box_safe_crop  # each experiment switches its own on


def test_f1_trains_on_full_frames_at_448_px_with_box_safe_zoom():
    v = Config.load(CONFIG, EXP / "f_dinov2_l14_448.yaml").vit
    assert v.img_size == 448 and v.box_safe_crop and not v.use_crops
    assert v.head_init == "probe:dinov2_l14_448"


def test_f2_trains_on_detector_crops_at_224_px():
    v = Config.load(CONFIG, EXP / "f_dinov2_l14_crops.yaml").vit
    assert v.img_size == 224 and v.use_crops and not v.box_safe_crop
    assert v.head_init == "probe:dinov2_l14_crops"


def test_a_typo_in_an_experiment_file_is_rejected(tmp_path):
    exp = tmp_path / "typo.yaml"
    exp.write_text("vit:\n  learning_rate: 0.001\n")  # the real key is `lr`
    with pytest.raises(ValueError, match="learning_rate"):
        Config.load(CONFIG, exp)


def test_head_init_must_name_a_probe():
    cfg = Config.load(CONFIG)
    cfg.vit.head_init = "dinov2_l14"
    with pytest.raises(ValueError):
        cfg.validate()


def test_box_safe_zoom_cannot_be_combined_with_detector_crops():
    cfg = Config.load(CONFIG)
    cfg.vit.box_safe_crop, cfg.vit.use_crops = True, True
    with pytest.raises(ValueError):
        cfg.validate()


def test_smoke_mode_trains_one_epoch_and_writes_to_its_own_folder():
    cfg = Config.load(CONFIG)
    normal_output = cfg.output_dir
    cfg.enable_smoke_mode()
    assert cfg.vit.epochs == 1 and cfg.vit.warmup_epochs == 0
    assert cfg.output_dir == normal_output / "smoke"
