r"""Run every step that produces the final submission (blend h2), in order.

    python scripts\run_pipeline.py --smoke            quick end-to-end check on a tiny subset
    python scripts\run_pipeline.py                    full run (~8 h on an RTX 3060 Laptop GPU, 6 GB)
    python scripts\run_pipeline.py --list             show the steps, their commands and times
    python scripts\run_pipeline.py --from train_f1    start at a step (e.g. after a crash)
    python scripts\run_pipeline.py --dry-run          print the commands without running them

Each step is one `python main.py ...` command: the same commands as in README.md,
so you can also copy them into Command Prompt one by one.

A full run is restartable: a long step whose output file already exists is skipped
(--force runs it again). A smoke run always starts from an empty outputs/smoke/.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

F1 = "f_dinov2_l14_448"    # fine-tuned on full frames, 448 px
F2 = "f_dinov2_l14_crops"  # fine-tuned on MegaDetector crops, 224 px
PROBES = ("probe:dinov2_l14_448", "probe:dinov2_l14_448_crops", "probe:dinov2_l14_crops")


@dataclass(frozen=True)
class Step:
    name: str                # id used by --from / --only
    args: tuple[str, ...]    # arguments after `python main.py`
    minutes: int             # measured duration of the full run on an RTX 3060 Laptop GPU (6 GB)
    what: str                # one-line description
    done: str = ""           # output file (relative to outputs/) that marks a long step as finished


STEPS: tuple[Step, ...] = (
    # 1. MegaDetector: where is the animal, and is there one at all?
    Step("detect", ("detect",), 8, "MegaDetector boxes for every image", "detections/summary.csv"),
    # 2. Frozen DINOv2-L features (computed once) + linear probes on top of them
    Step("features_full448", ("extract-features", "--backbone", "dinov2_l14_448"), 48,
         "DINOv2-L features: full frames, 448 px", "features/dinov2_l14_448/test.npy"),
    Step("features_crops448", ("extract-features", "--backbone", "dinov2_l14_448", "--crops"), 48,
         "DINOv2-L features: detector crops, 448 px", "features/dinov2_l14_448_crops/test.npy"),
    Step("features_crops224", ("extract-features", "--backbone", "dinov2_l14", "--crops"), 12,
         "DINOv2-L features: detector crops, 224 px", "features/dinov2_l14_crops/test.npy"),
    Step("probe_full448", ("probe", "--backbone", "dinov2_l14_448"), 1, "linear probe + LP-FT head (full 448)"),
    Step("probe_crops448", ("probe", "--backbone", "dinov2_l14_448", "--crops"), 1, "linear probe (crops 448)"),
    Step("probe_crops224", ("probe", "--backbone", "dinov2_l14", "--crops"), 1, "linear probe + LP-FT head (crops 224)"),
    # 3. Level-1 stacker over the three probes + MegaDetector numbers
    Step("stack", ("stack", "--name", "l1_v2", "--sources", *PROBES, "det"), 1, "level-1 stacker l1_v2"),
    # 4. Two fine-tuned DINOv2-L models: fold 0 first (best epoch, temperature, blend weights) ...
    Step("train_f1", ("train", "--exp", f"configs/experiments/{F1}.yaml"), 150,
         "fine-tune F1 (full frames, 448 px) on fold 0", f"vit/{F1}/fold0/metrics.json"),
    Step("predict_f1", ("predict", "--run", F1), 10, "F1 test predictions", f"vit/{F1}/submission.csv"),
    Step("train_f2", ("train", "--exp", f"configs/experiments/{F2}.yaml"), 60,
         "fine-tune F2 (detector crops, 224 px) on fold 0", f"vit/{F2}/fold0/metrics.json"),
    Step("predict_f2", ("predict", "--run", F2), 3, "F2 test predictions", f"vit/{F2}/submission.csv"),
    # 5a. Fold-0 blend: the reference the final blend is compared with
    Step("blend_f2b", ("blend", "--name", "f2b", "--sources", "stack:l1_v2", f"run:vit/{F1}", f"run:vit/{F2}"), 1,
         "level-2 blend of the fold-0 models (f2b)"),
    # 4b. ... then both models retrained on 100% of the training data
    Step("full_f1", ("train", "--run", F1, "--full"), 85, "retrain F1 on 100% of the data", f"vit/{F1}/full/train_full.json"),
    Step("predict_full_f1", ("predict", "--run", F1, "--full"), 10, "F1 (100%) test predictions",
         f"vit/{F1}/submission_full.csv"),
    Step("full_f2", ("train", "--run", F2, "--full"), 45, "retrain F2 on 100% of the data", f"vit/{F2}/full/train_full.json"),
    Step("predict_full_f2", ("predict", "--run", F2, "--full"), 3, "F2 (100%) test predictions",
         f"vit/{F2}/submission_full.csv"),
    # 5b. Final blend -> outputs/blend/h2/submission.csv
    Step("blend_h2", ("blend", "--name", "h2", "--vs", "blend:f2b", "--sources", "stack:l1_v2",
                      f"run:vit/{F1}@full", f"run:vit/{F2}@full"), 1,
         "FINAL level-2 blend h2 -> outputs/blend/h2/submission.csv"),
)


def select_steps(start: str | None = None, only: list[str] | None = None) -> list[Step]:
    names = [s.name for s in STEPS]
    for n in [start, *(only or [])]:
        if n and n not in names:
            raise SystemExit(f"Unknown step '{n}'. Steps: {', '.join(names)}")
    steps = list(STEPS[names.index(start):]) if start else list(STEPS)
    return [s for s in steps if not only or s.name in only]


def command(step: Step, smoke: bool, device: str) -> list[str]:
    return [sys.executable, "main.py", *step.args, "--device", device, *(["--smoke"] if smoke else [])]


def _fmt_minutes(m: float) -> str:
    return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, written to outputs/smoke/")
    parser.add_argument("--device", default="0", help="CUDA device index (default 0) or 'cpu'")
    parser.add_argument("--from", dest="start", metavar="STEP", help="start at this step")
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    parser.add_argument("--force", action="store_true", help="run long steps even if their output exists")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args(argv)

    steps = select_steps(args.start, args.only)
    if args.list:
        for i, s in enumerate(STEPS, 1):
            print(f"{i:>2}. {s.name:<17} ~{_fmt_minutes(s.minutes):>7}  {s.what}\n      python main.py {' '.join(s.args)}")
        print(f"\nFull run: about {_fmt_minutes(sum(s.minutes for s in STEPS))} on an RTX 3060 Laptop GPU (6 GB).")
        return 0

    out_dir = ROOT / "outputs" / ("smoke" if args.smoke else "")
    if args.smoke and not args.dry_run and not args.start and not args.only and out_dir.exists():
        print(f"Smoke run: removing the previous smoke outputs in {out_dir}")
        shutil.rmtree(out_dir)

    t_run = time.time()
    for i, step in enumerate(steps, 1):
        cmd = command(step, args.smoke, args.device)
        shown = "python " + " ".join(cmd[1:])
        if step.done and not args.smoke and not args.force and (out_dir / step.done).exists():
            print(f"[{i}/{len(steps)}] skip {step.name}: {step.done} already exists (use --force to redo)")
            continue
        estimate = "" if args.smoke else f", ~{_fmt_minutes(step.minutes)}"
        print(f"\n[{i}/{len(steps)}] {step.name}: {step.what}{estimate}\n>>> {shown}", flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        code = subprocess.call(cmd, cwd=ROOT)
        if code != 0:
            print(f"\nStep '{step.name}' FAILED (exit code {code}) after {_fmt_minutes((time.time() - t0) / 60)}.")
            print(f"Fix the problem, then resume with: python scripts\\run_pipeline.py --from {step.name}"
                  + (" --smoke" if args.smoke else ""))
            return 1
        print(f"[{i}/{len(steps)}] {step.name} done in {_fmt_minutes((time.time() - t0) / 60)}", flush=True)

    if not args.dry_run:
        final = out_dir / "blend" / "h2"
        print(f"\nAll steps finished in {_fmt_minutes((time.time() - t_run) / 60)}.")
        if args.smoke:
            print(f"Smoke run OK: every step works end to end (outputs in {out_dir}).")
        else:
            print(f"Final submission: {final / 'submission.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
