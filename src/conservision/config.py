"""Typed configuration loaded from configs/config.yaml (+ an optional experiment overlay)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class PathsConfig:
    data_dir: str = "."
    train_features_csv: str = "train_features.csv"
    train_labels_csv: str = "train_labels.csv"
    test_features_csv: str = "test_features.csv"
    submission_format_csv: str = "submission_format.csv"
    output_dir: str = "outputs"


@dataclass
class SplitConfig:
    n_folds: int = 5


@dataclass
class PreprocessConfig:
    crop_bottom_ratio: float = 0.10


@dataclass
class AugmentConfig:
    rrc_scale_min: float = 0.4
    rrc_ratio: tuple[float, float] = (0.75, 1.78)
    hflip_p: float = 0.5
    affine_p: float = 0.3
    affine_degrees: float = 10
    affine_translate: float = 0.05
    color_jitter_p: float = 0.8
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.3
    hue: float = 0.02
    grayscale_p: float = 0.2
    blur_p: float = 0.2
    autocontrast_p: float = 0.1
    equalize_p: float = 0.1
    erasing_p: float = 0.25


@dataclass
class TimmConfig:
    """Fine-tuning settings for a timm backbone (config section `vit:`).

    Defaults = the shared recipe of the two fine-tuned models in the final blend.
    """

    backbone: str = "vit_large_patch14_reg4_dinov2.lvd142m"
    pretrained: bool = True
    img_size: int = 224
    batch_size: int = 8
    accum_steps: int = 4
    grad_checkpointing: bool = True
    epochs: int = 6
    lr: float = 3e-5
    head_lr_mult: float = 3.0
    weight_decay: float = 0.05
    warmup_epochs: float = 1
    label_smoothing: float = 0.05
    drop_path_rate: float = 0.1
    patience: int = 2
    num_workers: int = 4
    tta: bool = True
    predict_batch_size: int = 32
    ema_decay: float = 0.999      # >0 keeps an exponential moving average of the weights
    layer_decay: float = 0.85     # <1 gives earlier blocks a smaller LR (layer-wise LR decay)
    freeze_blocks: int = 16       # freeze embeddings + the first N blocks (fits ViT-L into 6 GB)
    head_init: str = ""           # "probe:<feature key>" = start the head from that linear probe (LP-FT)
    use_crops: bool = False       # train/predict on MegaDetector crops instead of full frames
    box_safe_crop: bool = False   # training zoom keeps the MegaDetector box in view (small animals)
    box_safe_nobox_min_scale: float = 0.8  # animal photo without a box: zoom only into 80-100% of the frame


@dataclass
class BackboneSpec:
    """One frozen feature extractor (see `features.backbones` in config.yaml)."""

    timm_name: str = ""
    img_size: int = 224
    batch_size: int = 32


@dataclass
class FeaturesConfig:
    backbones: dict[str, BackboneSpec] = field(default_factory=dict)
    num_workers: int = 4
    tta: bool = True  # average the features of the image and its mirror


@dataclass
class ProbeConfig:
    # L2 strengths tried for the softmax-regression probe (chosen by site-grouped inner CV).
    l2_grid: list[float] = field(default_factory=lambda: [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
    inner_folds: int = 3
    max_iter: int = 300


@dataclass
class DetectionConfig:
    weights: str = "MDV6-yolov9-c.pt"
    weights_url: str = "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1"
    imgsz: int = 640
    conf: float = 0.05            # keep every box above this (low: the stacker learns what to trust)
    batch_size: int = 32
    crop_conf: float = 0.2        # a box must reach this confidence to be used as the crop
    crop_expand: float = 0.2      # add 20% context on each side of the box
    min_crop_px: int = 64         # never crop smaller than this (tiny boxes keep some context)
    chunk_size: int = 2000        # results are saved per chunk, so an interrupted run resumes


@dataclass
class StackConfig:
    l2_grid: list[float] = field(default_factory=lambda: [1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    cv_folds: int = 5             # site-grouped CV used to score the stacker honestly


@dataclass
class BlendConfig:
    """Level 2 of the ensemble: a weighted geometric mean of a few sources."""

    cv_folds: int = 5             # site-grouped CV used to score the blend honestly
    bootstrap: int = 1000         # site resamples used to estimate how often the blend wins
    min_gain: float = 0.02        # log-loss gain needed before a blend is worth a submission ...
    min_win_rate: float = 0.8     # ... and the share of site resamples in which it must win


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively overlay `override` on `base` (used for experiment files)."""
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _build(cls, raw: dict | None):
    """Create a dataclass from a dict, rejecting unknown keys (catches YAML typos early)."""
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def _build_features(raw: dict | None) -> FeaturesConfig:
    raw = dict(raw or {})
    backbones = {k: _build(BackboneSpec, v) for k, v in (raw.pop("backbones", None) or {}).items()}
    for key, spec in backbones.items():
        if not spec.timm_name:
            raise ValueError(f"features.backbones.{key} needs a timm_name.")
    return _build(FeaturesConfig, {**raw, "backbones": backbones})


@dataclass
class Config:
    root: Path
    seed: int
    classes: list[str]
    paths: PathsConfig
    split: SplitConfig
    preprocess: PreprocessConfig
    augment: AugmentConfig
    vit: TimmConfig
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    stack: StackConfig = field(default_factory=StackConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    smoke: bool = False  # set by `--smoke`: tiny subset, 1 epoch, separate output folder
    run_name: str = "baseline"  # experiment name: outputs/vit/<run_name>/fold<k>/
    raw: dict = field(default_factory=dict, repr=False)  # merged YAML
    overrides: dict = field(default_factory=dict)  # only the keys the experiment file changed
    source_path: Path | None = None  # the base config.yaml this was loaded from

    @classmethod
    def load(cls, path: str | Path, experiment: str | Path | None = None) -> "Config":
        """Load the base config, optionally overlaid with an experiment file.

        An experiment file (configs/experiments/<name>.yaml) holds ONLY the keys it
        changes, so every experiment is a small, reviewable diff from the base recipe.
        Its file name becomes the run name unless the file sets `run_name`.
        """
        path = Path(path).resolve()
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        run_name, exp = "baseline", {}
        if experiment:
            exp_path = Path(experiment).resolve()
            with open(exp_path, encoding="utf-8") as fh:
                exp = yaml.safe_load(fh) or {}
            run_name = exp.pop("run_name", exp_path.stem)
            exp.pop("description", None)  # free-text note, not a setting
            raw = deep_merge(raw, exp)
        # The config lives in <root>/configs/, so relative paths resolve against <root>.
        root = path.parent.parent
        cfg = cls(
            root=root,
            seed=int(raw.get("seed", 42)),
            classes=list(raw["classes"]),
            paths=_build(PathsConfig, raw.get("paths")),
            split=_build(SplitConfig, raw.get("split")),
            preprocess=_build(PreprocessConfig, raw.get("preprocess")),
            augment=_build(AugmentConfig, raw.get("augment")),
            vit=_build(TimmConfig, raw.get("vit")),
            features=_build_features(raw.get("features")),
            probe=_build(ProbeConfig, raw.get("probe")),
            detection=_build(DetectionConfig, raw.get("detection")),
            stack=_build(StackConfig, raw.get("stack")),
            blend=_build(BlendConfig, raw.get("blend")),
            run_name=run_name,
            raw=raw,
            overrides=exp,
            source_path=path,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if len(self.classes) != len(set(self.classes)):
            raise ValueError("Duplicate class names in config.")
        if not 0.0 <= self.preprocess.crop_bottom_ratio < 0.5:
            raise ValueError("preprocess.crop_bottom_ratio must be in [0, 0.5).")
        if self.split.n_folds < 2:
            raise ValueError("split.n_folds must be >= 2.")
        m = self.vit
        if not 0.0 < m.layer_decay <= 1.0:
            raise ValueError("vit.layer_decay must be in (0, 1].")
        if not 0.0 <= m.ema_decay < 1.0:
            raise ValueError("vit.ema_decay must be in [0, 1).")
        if m.accum_steps < 1:
            raise ValueError("vit.accum_steps must be >= 1.")
        if m.head_init and not m.head_init.startswith("probe:"):
            raise ValueError("vit.head_init must look like 'probe:<feature key>'.")
        # Box-safe zoom needs boxes in FULL-frame coordinates; a crop model has no frame left to zoom in.
        if m.box_safe_crop and m.use_crops:
            raise ValueError("vit: box_safe_crop and use_crops cannot both be true.")
        if not 0.0 < m.box_safe_nobox_min_scale <= 1.0:
            raise ValueError("vit.box_safe_nobox_min_scale must be in (0, 1].")

    def resolve(self, p: str | Path) -> Path:
        """Turn a config-relative path into an absolute one."""
        p = Path(p)
        return p if p.is_absolute() else (self.root / p)

    @property
    def output_dir(self) -> Path:
        out = self.resolve(self.paths.output_dir)
        return out / "smoke" if self.smoke else out

    def enable_smoke_mode(self) -> None:
        """Shrink everything for a fast end-to-end check of the pipeline."""
        self.smoke = True
        self.vit.epochs = 1
        self.vit.warmup_epochs = 0
