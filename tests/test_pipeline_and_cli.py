"""The command line (main.py), the end-to-end runner (scripts/run_pipeline.py) and smoke mode."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conservision.config import Config
from conservision.pipeline import ExperimentPipeline

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config.yaml"


def _load_script(name: str, path: Path):
    """Import a script that is not inside a package (main.py, scripts/run_pipeline.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here while the file runs
    spec.loader.exec_module(module)
    return module


cli = _load_script("cli_main", ROOT / "main.py")
runner = _load_script("run_pipeline", ROOT / "scripts" / "run_pipeline.py")


# ---------------------------------------------------------------------- CLI
@pytest.mark.parametrize("step", runner.STEPS, ids=lambda s: s.name)
def test_every_runner_step_is_a_valid_command(step):
    args = cli.build_parser().parse_args([*step.args, "--device", "cpu", "--smoke"])
    assert args.command == step.args[0] and args.smoke and args.device == "cpu"


@pytest.mark.parametrize("argv", [["prepare-yolo"], ["compare"], ["train", "--model", "yolo"],
                                  ["train", "--model", "convnext"]], ids=" ".join)
def test_commands_of_removed_models_are_rejected(argv):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def test_blend_and_full_retrain_arguments_parse():
    parser = cli.build_parser()
    args = parser.parse_args(["blend", "--name", "h2", "--sources", "stack:x", "run:vit/y@full", "--vs", "blend:z"])
    assert args.sources == ["stack:x", "run:vit/y@full"] and args.vs == "blend:z"
    assert parser.parse_args(["train", "--run", "r", "--full"]).full
    assert parser.parse_args(["predict", "--run", "r", "--full"]).model == "vit"  # the default model


def test_exp_and_run_cannot_be_combined():
    with pytest.raises(SystemExit, match="either --exp"):
        cli.main(["train", "--exp", "x.yaml", "--run", "x", "--device", "cpu"])


def test_reopening_an_unknown_run_explains_what_is_missing(tmp_path):
    cfg_path = tmp_path / "configs" / "config.yaml"
    cfg_path.parent.mkdir()
    cfg_path.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")  # outputs/ then lives in tmp_path
    with pytest.raises(SystemExit, match="not found"):
        cli.main(["predict", "--run", "never_trained", "--config", str(cfg_path), "--device", "cpu"])


def test_full_retrain_needs_a_run_name():
    with pytest.raises(SystemExit, match="--run"):
        cli.main(["train", "--full", "--device", "cpu"])


# ------------------------------------------------------------------- runner
def test_runner_steps_only_use_outputs_of_earlier_steps():
    """Walk the step list and check each command finds what it reads (detections,
    features, probes, LP-FT heads, trained runs, stacks, blends) already made."""
    parser = cli.build_parser()
    made = set()
    for step in runner.STEPS:
        a = parser.parse_args(list(step.args))
        if a.command == "detect":
            made.add("det")
        elif a.command in ("extract-features", "probe"):
            (backbone,) = a.backbone
            key = f"{backbone}_crops" if a.crops else backbone
            if a.command == "extract-features":
                assert "det" in made or not a.crops, step.name  # crops come from the detector
                made.add(f"features:{key}")
            else:
                assert f"features:{key}" in made, step.name
                made.add(f"probe:{key}")
        elif a.command in ("stack", "blend"):
            for source in [*a.sources, *([a.vs] if getattr(a, "vs", None) else [])]:
                assert source in made, f"{step.name} reads {source} before it exists"
            made.add(f"{a.command}:{a.name}")
        elif a.command == "train" and a.full:
            assert f"trained:{a.run}" in made, step.name  # the fold-0 run sets the epoch count
            made.add(f"trained:{a.run}@full")
        elif a.command == "train":
            vit = Config.load(CONFIG, ROOT / a.exp).vit
            assert not vit.head_init or vit.head_init in made, f"{step.name} needs {vit.head_init}"
            assert "det" in made or not (vit.use_crops or vit.box_safe_crop), step.name
            made.add(f"trained:{Path(a.exp).stem}")
        elif a.command == "predict":
            suffix = "@full" if a.full else ""
            assert f"trained:{a.run}{suffix}" in made, step.name
            made.add(f"run:vit/{a.run}{suffix}")
        else:
            pytest.fail(f"unexpected command in {step.name}: {a.command}")
    assert "blend:h2" in made


def test_runner_ends_with_the_final_blend_of_the_100_percent_models():
    final = runner.STEPS[-1]
    assert final.name == "blend_h2"
    assert "run:vit/f_dinov2_l14_448@full" in final.args and "run:vit/f_dinov2_l14_crops@full" in final.args


def test_runner_selects_steps_by_name():
    assert runner.select_steps(start="train_f1")[0].name == "train_f1"
    assert [s.name for s in runner.select_steps(only=["stack", "blend_h2"])] == ["stack", "blend_h2"]
    with pytest.raises(SystemExit, match="Unknown step"):
        runner.select_steps(start="no_such_step")


def test_runner_dry_run_prints_every_command_and_runs_nothing(capsys):
    assert runner.main(["--dry-run", "--smoke", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    for step in runner.STEPS:
        assert "main.py " + " ".join(step.args) + " --device cpu --smoke" in out, step.name


def test_runner_skips_a_long_step_whose_output_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "outputs" / "detections").mkdir(parents=True)
    (tmp_path / "outputs" / "detections" / "summary.csv").write_text("id\n")
    runner.main(["--only", "detect", "--dry-run"])
    assert "skip detect" in capsys.readouterr().out
    runner.main(["--only", "detect", "--dry-run", "--force"])
    assert "skip detect" not in capsys.readouterr().out


# --------------------------------------------------------------- smoke mode
def test_smoke_commands_share_one_small_subset(toy_cfg):
    """Every command is a new process; each must pick the SAME images, or a later
    step would not find the outputs of an earlier one."""
    toy_cfg.enable_smoke_mode()
    first, second = ExperimentPipeline(toy_cfg, device="cpu"), ExperimentPipeline(toy_cfg, device="cpu")
    train = first.train_items()
    assert abs(len(train) - ExperimentPipeline.SMOKE_TRAIN_IMAGES) <= len(toy_cfg.classes)
    assert train["id"].tolist() == second.train_items()["id"].tolist()
    fold_train, fold_val = first.data.get_fold(0, train)
    assert len(fold_val) > 0 and set(fold_train["id"]) | set(fold_val["id"]) == set(train["id"])
    fmt = pd.read_csv(toy_cfg.resolve("submission_format.csv"))
    assert first.test_items()["id"].tolist() == fmt["id"].head(ExperimentPipeline.SMOKE_TEST_IMAGES).tolist()


def test_smoke_predictions_are_a_plain_file_for_the_smoke_images(toy_cfg, tmp_path):
    toy_cfg.enable_smoke_mode()
    pipe = ExperimentPipeline(toy_cfg, device="cpu")
    ids = pipe.test_items()["id"].tolist()
    probs = np.random.default_rng(0).random((len(ids), len(toy_cfg.classes)))
    out = pd.read_csv(pipe._write_predictions(ids, probs, tmp_path / "smoke.csv"))
    assert out["id"].tolist() == ids
    np.testing.assert_allclose(out[toy_cfg.classes].sum(axis=1), 1.0, atol=1e-6)


def test_real_runs_only_write_complete_submissions(toy_cfg, tmp_path):
    pipe = ExperimentPipeline(toy_cfg, device="cpu")
    ids = pipe.test_items()["id"].tolist()
    probs = np.full((len(ids), len(toy_cfg.classes)), 1 / len(toy_cfg.classes))
    assert pipe._write_predictions(ids, probs, tmp_path / "submission.csv").exists()
    with pytest.raises(ValueError, match="id mismatch"):
        pipe._write_predictions(ids[:5], probs[:5], tmp_path / "partial.csv")
