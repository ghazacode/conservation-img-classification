r"""Command-line entry point. Run every command from the project folder.

The final model ("blend h2", public log loss 0.5661) is built in this order
(scripts\run_pipeline.py runs the whole list for you):

    1. MegaDetector
       python main.py detect
    2. Frozen DINOv2-L features + linear probes
       python main.py extract-features --backbone dinov2_l14_448
       python main.py extract-features --backbone dinov2_l14_448 --crops
       python main.py extract-features --backbone dinov2_l14 --crops
       python main.py probe --backbone dinov2_l14_448
       python main.py probe --backbone dinov2_l14_448 --crops
       python main.py probe --backbone dinov2_l14 --crops
    3. Level-1 stacker
       python main.py stack --name l1_v2 --sources probe:dinov2_l14_448 probe:dinov2_l14_448_crops probe:dinov2_l14_crops det
    4. Fine-tune two DINOv2-L models on fold 0, then retrain them on 100% of the data
       python main.py train   --exp configs\experiments\f_dinov2_l14_448.yaml
       python main.py predict --run f_dinov2_l14_448
       python main.py train   --exp configs\experiments\f_dinov2_l14_crops.yaml
       python main.py predict --run f_dinov2_l14_crops
       python main.py train   --run f_dinov2_l14_448 --full
       python main.py predict --run f_dinov2_l14_448 --full
       python main.py train   --run f_dinov2_l14_crops --full
       python main.py predict --run f_dinov2_l14_crops --full
    5. Level-2 blend -> outputs\blend\h2\submission.csv
       python main.py blend --name f2b --sources stack:l1_v2 run:vit/f_dinov2_l14_448 run:vit/f_dinov2_l14_crops
       python main.py blend --name h2 --vs blend:f2b --sources stack:l1_v2 run:vit/f_dinov2_l14_448@full run:vit/f_dinov2_l14_crops@full

Inspection: preview-aug, detect-report, probe-report.
Add --smoke to any command for a tiny end-to-end check written to outputs\smoke\.

--exp  overlays an experiment file on config.yaml; the run is named after the file.
--run  re-opens a finished run by name (its settings come from its experiment.yaml).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from conservision.config import Config  # noqa: E402
from conservision.models import MODEL_REGISTRY  # noqa: E402
from conservision.pipeline import ExperimentPipeline  # noqa: E402

DEFAULT_MODEL = "vit"


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"), help="path to config.yaml")
    common.add_argument("--device", default="0", help="CUDA device index (default 0) or 'cpu'")
    common.add_argument("--smoke", action="store_true", help="tiny subset + 1 epoch, written to outputs/smoke/")
    common.add_argument("--exp", help="experiment file overlaid on the config (configs/experiments/*.yaml)")
    common.add_argument("--run", help="name of a finished run to re-open (outputs/vit/<run>/)")

    parser = argparse.ArgumentParser(description="Conser-vision camera-trap classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    models = list(MODEL_REGISTRY)

    def model_arg(p):
        p.add_argument("--model", default=DEFAULT_MODEL, choices=models, help="model backend (default: vit)")

    def backbone_args(p):
        p.add_argument("--backbone", nargs="*", help="feature keys from config.yaml `features.backbones` (default: all)")
        p.add_argument("--crops", action="store_true", help="use MegaDetector crops instead of full frames")

    # ---- 1. MegaDetector
    sub.add_parser("detect", parents=[common], help="MegaDetector over every image (resumable)")
    sub.add_parser("detect-report", parents=[common], help="how well the detector separates blank from animal")

    # ---- 2. frozen features + probes
    p = sub.add_parser("extract-features", parents=[common], help="run frozen backbones over all images")
    backbone_args(p)
    p = sub.add_parser("probe", parents=[common], help="linear probe on stored features (fold 0 + 5-fold OOF)")
    backbone_args(p)
    p.add_argument("--fold", type=int, default=0)

    p = sub.add_parser("probe-report", parents=[common], help="table of every probe, best first")
    p.add_argument("--fold", type=int, default=0)

    # ---- 3. level-1 stacker
    p = sub.add_parser("stack", parents=[common], help="stack sources, score with site-grouped CV, save predictions")
    p.add_argument("--sources", nargs="+", required=True, metavar="SOURCE", help="probe:<key>  run:vit/<run>  det")
    p.add_argument("--name", default="final", help="output folder name: outputs/stack/<name>/")

    # ---- 4. fine-tuning
    p = sub.add_parser("train", parents=[common], help="fine-tune on one fold, or retrain a finished run on 100%% (--full)")
    model_arg(p)
    p.add_argument("--fold", type=int, default=0, help="validation fold (default 0)")
    p.add_argument("--full", action="store_true",
                   help="retrain a finished run (--run) on 100%% of the training data, for its fold-0 best epoch count")
    p.add_argument("--epochs", type=int, help="override epochs from the config")
    p.add_argument("--batch-size", type=int, help="override batch size from the config")
    p = sub.add_parser("predict", parents=[common], help="predict the test set -> outputs/vit/<run>/submission.csv")
    model_arg(p)
    p.add_argument("--fold", type=int, default=0, help="which trained fold to use (default 0)")
    p.add_argument("--full", action="store_true", help="use the 100%%-data model -> submission_full.csv")

    # ---- 5. level-2 blend
    p = sub.add_parser("blend", parents=[common],
                       help="weighted geometric mean of a stack and fine-tuned runs, with a site bootstrap")
    p.add_argument("--sources", nargs="+", required=True, metavar="SOURCE",
                   help="stack:<name>  run:vit/<run>[@full]  probe:<key>  blend:<name>")
    p.add_argument("--name", required=True, help="output folder name: outputs/blend/<name>/")
    p.add_argument("--vs", metavar="SOURCE", help="reference to beat, e.g. blend:f2b (default: the best single source)")

    # ---- inspection
    p = sub.add_parser("preview-aug", parents=[common], help="save a grid of augmented training images")
    p.add_argument("--rows", type=int, default=6)
    return parser


def load_config(args) -> Config:
    """Base config + experiment overlay. With --run, the run's own saved overlay is used."""
    if args.exp and args.run:
        raise SystemExit("Use either --exp (new/explicit settings) or --run (re-open a finished run), not both.")
    if args.run:
        cfg = Config.load(args.config)
        model = getattr(args, "model", DEFAULT_MODEL)
        out = cfg.resolve(cfg.paths.output_dir) / ("smoke" if args.smoke else "")
        snapshot = out / model / args.run / "experiment.yaml"
        if not snapshot.exists():
            raise SystemExit(f"Run '{args.run}' not found: {snapshot} is missing. Train it first with --exp.")
        cfg = Config.load(args.config, snapshot)
        cfg.run_name = args.run
        return cfg
    return Config.load(args.config, args.exp)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args)
    if args.smoke:
        cfg.enable_smoke_mode()
    if getattr(args, "epochs", None):
        cfg.vit.epochs = args.epochs
    if getattr(args, "batch_size", None):
        cfg.vit.batch_size = args.batch_size

    pipe = ExperimentPipeline(cfg, device=args.device)
    if args.command == "detect":
        pipe.detect()
    elif args.command == "detect-report":
        pipe.detect_report()
    elif args.command == "extract-features":
        for backbone in pipe.backbones(args.backbone):
            pipe.extract_features(backbone, args.crops)
    elif args.command == "probe":
        for backbone in pipe.backbones(args.backbone):
            pipe.run_probe(backbone, args.crops, args.fold)
    elif args.command == "probe-report":
        pipe.probe_report(args.fold)
    elif args.command == "stack":
        pipe.stack(args.sources, args.name)
    elif args.command == "train":
        if args.full:
            if not args.run:
                raise SystemExit("--full retrains a finished run: add --run <name> (e.g. --run f_dinov2_l14_448).")
            pipe.train_full(args.model)
        else:
            pipe.train(args.model, args.fold)
    elif args.command == "predict":
        pipe.predict(args.model, args.fold, full=args.full)
    elif args.command == "blend":
        pipe.blend(args.sources, args.name, args.vs)
    elif args.command == "preview-aug":
        pipe.preview_augmentations(args.rows)


# Required on Windows: DataLoader workers are spawned as new processes that re-import
# this file; the guard stops them from re-running the command themselves.
if __name__ == "__main__":
    main()
