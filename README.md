# Conser-vision: camera-trap species classification

Camera traps in Taï National Park, Côte d'Ivoire, take thousands of photos, and many of them are empty. For every photo, this project predicts eight probabilities: seven animal groups plus `blank` (no animal). It is an entry to DrivenData's practice competition [Conser-vision](https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/). The score is multi-class **log loss**, so lower is better, and an overconfident mistake costs a lot.

**Final result:** public log loss **0.5661**, rank 7 on the public leaderboard when it was submitted (December 2026). The first fine-tuned CNN scored 1.0613.

> **New to the project?** Read the illustrated guide [docs/index.html](docs/index.html), which explains every stage with diagrams and tables. Download it and open it in a browser, or publish it with GitHub Pages: *Settings → Pages → Deploy from a branch → `main`, folder `/docs`*.

## Results

Each row is one leaderboard submission. The code in this repository builds the last row. The earlier rows are the development history; their plans are in [docs/history/](docs/history/).

| Submission | What changed | Public log loss |
|---|---|---|
| ConvNeXt-T fine-tune | ConvNeXt-Tiny (ImageNet-22k) fine-tuned on fold 0 | 1.0613 |
| DINOv2-L probe | frozen DINOv2 ViT-L features + logistic regression, 224 px | 0.9248 |
| Stack of probes + detector | probes on 448 px frames and on MegaDetector crops, plus detector numbers | 0.7316 |
| Stack + fine-tune | adds a DINOv2-L fine-tuned at 224 px | 0.7136 |
| Blend f1 | two-level ensemble: the stack + F1 (fine-tuned at 448 px) + the 224 px fine-tune | 0.5891 |
| Blend f2b | swaps in F2, fine-tuned on detector crops | 0.5756 |
| **Blend h2** | **f2b with F1 and F2 retrained on 100% of the training data** | **0.5661** |

Validation scores of the parts of h2. All of them are measured on camera sites the model did not train on.

| Model | Validation | Log loss | Accuracy |
|---|---|---|---|
| Probe: full frames, 448 px | 5-fold out-of-fold | 0.7586 | |
| Probe: detector crops, 448 px | 5-fold out-of-fold | 0.7422 | |
| Probe: detector crops, 224 px | 5-fold out-of-fold | 0.7815 | |
| Stacker `l1_v2` (3 probes + detector numbers) | 5-fold out-of-fold | 0.7094 | 74.8% |
| F1: ViT-L fine-tuned on full frames, 448 px | fold 0 | 0.7456 | 75.7% |
| F2: ViT-L fine-tuned on detector crops, 224 px | fold 0 | 0.7266 | 77.3% |
| Blend f2b / h2 (stack + F1 + F2) | fold 0, site-grouped CV | **0.6973** | 79.5% |

Fold 0 is harder than the test set. One site (S0038, 429 photos, mostly labelled leopard) accounts for 36% of its loss.

## How it works

```mermaid
flowchart LR
    P["Photo<br/>info bar cut off"] --> MD["MegaDetector v6<br/>animal boxes"]
    P --> FF["DINOv2-L features<br/>full frame, 448 px"]
    MD --> CR["Close-up crops"]
    CR --> FC["DINOv2-L features<br/>crops, 448 + 224 px"]
    FF --> PR["3 linear probes"]
    FC --> PR
    PR --> ST["Level 1<br/>stacker l1_v2"]
    MD -- "5 detector numbers" --> ST
    P --> F1["F1: ViT-L fine-tuned<br/>full frames, 448 px"]
    CR --> F2["F2: ViT-L fine-tuned<br/>crops, 224 px"]
    ST --> BL["Level 2<br/>blend h2"]
    F1 -- "retrained on 100%" --> BL
    F2 -- "retrained on 100%" --> BL
    BL --> S["submission.csv"]
```

1. **Preprocess.** Cut off the bottom 10% of every photo. That strip holds the camera brand and timestamp, which identify the site, and a model that learns sites fails on the new test sites. Then resize the photo to a square without cropping, so animals at the edges stay in view.
2. **Find the animal.** [MegaDetector v6](https://github.com/microsoft/CameraTraps), a public camera-trap detector, returns boxes. They become square close-ups (crops) plus five numbers per photo: top animal confidence, number of animals, top person confidence, box area, and whether there is a box.
3. **Frozen features, probes, stacker.** A frozen [DINOv2](https://github.com/facebookresearch/dinov2) ViT-L/14 turns each full frame (448 px) and each crop (448 px and 224 px) into a feature vector. A logistic regression ("linear probe") on each feature set gives class probabilities. A level-1 **stacker** combines the three probes with the detector numbers. It is fitted with site-grouped 5-fold CV, so all 16,488 training photos get honest predictions.
4. **Fine-tune twice.** DINOv2 ViT-L is fine-tuned on full frames at 448 px (**F1**, with a "box-safe" random zoom that never cuts the animal out) and on detector crops at 224 px (**F2**). The recipe fits a 6 GB GPU:
   - The head starts from the probe (LP-FT), and the first 16 of 24 blocks stay frozen.
   - Learning rates shrink layer by layer from the top (layer decay), and the saved weights are an exponential moving average (EMA).
   - Training uses label smoothing and stops early on fold-0 log loss. A temperature fitted on fold 0 then calibrates the probabilities.
5. **Blend.** A level-2 **weighted geometric mean** of the stack, F1 and F2, with a single temperature. Its weights are fitted on fold 0. Site-grouped CV scores it, and a 1,000-sample site bootstrap checks that it beats the previous best. F1 and F2 are then retrained on 100% of the training photos, and the same blend of the retrained models (h2) gives the final test predictions.

**Validation.** The 51 test sites never appear in training, so validation holds out whole camera sites too: `StratifiedGroupKFold`, 5 folds grouped by `site`. Fold 0 (28 sites, 3,183 photos) scores every fine-tuned model and every blend.

## Run it yourself

### 1. Requirements

- An NVIDIA GPU with 6 GB of memory or more. The project was developed on an RTX 3060 Laptop GPU.
- Python 3.10 or newer (tested on 3.12).
- About 20 GB of free disk: Python packages 4.5 GB, model weights 1.3 GB, data 0.6 GB, outputs 10 GB including the smoke run.
- Internet the first time, to download the DINOv2-L weights (from Hugging Face) and the MegaDetector weights (from Zenodo).

The commands are for Windows Command Prompt. On Linux or macOS, use `/` in paths and `source .venv/bin/activate`.

### 2. Install

```bat
git clone <this repository's URL>
cd <repository folder>
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `True` and your GPU's name. PyTorch is installed first, from its CUDA index, because a plain `pip install torch` can give the CPU-only build.

### 3. Get the data

The competition data is not part of this repository. Create a free DrivenData account, accept the competition rules, download the files from the [data page](https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/data/), and unpack them into the project folder:

```text
train_features\        16,488 photos (.jpg)
test_features\          4,464 photos (.jpg)
train_features.csv      id, filepath, site
train_labels.csv        id + one column per class (one-hot)
test_features.csv       id, filepath, site
submission_format.csv   the column order of a submission
```

To keep the data somewhere else, change the `paths` section of [configs/config.yaml](configs/config.yaml).

### 4. Check that everything works

```bat
python -m pytest
python scripts\run_pipeline.py --smoke
```

- **Tests:** 103 tests in about 15 seconds. They build a small fake dataset, so they need neither the data nor a GPU.
- **Smoke run:** all 18 steps of the real pipeline on about 480 training and 48 test photos, one epoch per model, written to `outputs\smoke\`. It takes about 17 minutes on the RTX 3060 Laptop GPU, plus a one-time download of about 1.3 GB of weights, and should end with `Smoke run OK`. Delete `outputs\smoke\` afterwards to free 4.5 GB.

### 5. Full run (about 8 hours)

```bat
python scripts\run_pipeline.py
```

It runs the 18 steps below in order and ends with `Final submission: outputs\blend\h2\submission.csv`. Upload that file on the competition's submissions page.

- **If the run stops,** run the same command again. Finished long steps are skipped, and detection resumes from its last saved chunk.
- **Other options:**

| Command | What it does |
|---|---|
| `python scripts\run_pipeline.py --list` | show the steps, their commands and times |
| `python scripts\run_pipeline.py --from train_f2` | start at a named step |
| `python scripts\run_pipeline.py --only blend_h2` | run only the named steps |
| `python scripts\run_pipeline.py --dry-run` | print the commands without running them |
| `python scripts\run_pipeline.py --force` | rerun steps whose output already exists |

### The 18 steps

Each step is one `python main.py ...` command, so you can also run them one by one. Times were measured on an RTX 3060 Laptop GPU (6 GB).

| # | Step | Command (after `python main.py`) | Time |
|---|---|---|---|
| 1 | `detect` | `detect` | 8 min |
| 2 | `features_full448` | `extract-features --backbone dinov2_l14_448` | 48 min |
| 3 | `features_crops448` | `extract-features --backbone dinov2_l14_448 --crops` | 48 min |
| 4 | `features_crops224` | `extract-features --backbone dinov2_l14 --crops` | 12 min |
| 5 | `probe_full448` | `probe --backbone dinov2_l14_448` | 1 min |
| 6 | `probe_crops448` | `probe --backbone dinov2_l14_448 --crops` | 1 min |
| 7 | `probe_crops224` | `probe --backbone dinov2_l14 --crops` | 1 min |
| 8 | `stack` | `stack --name l1_v2 --sources probe:dinov2_l14_448 probe:dinov2_l14_448_crops probe:dinov2_l14_crops det` | 1 min |
| 9 | `train_f1` | `train --exp configs/experiments/f_dinov2_l14_448.yaml` | 2.5 h |
| 10 | `predict_f1` | `predict --run f_dinov2_l14_448` | 10 min |
| 11 | `train_f2` | `train --exp configs/experiments/f_dinov2_l14_crops.yaml` | 60 min |
| 12 | `predict_f2` | `predict --run f_dinov2_l14_crops` | 3 min |
| 13 | `blend_f2b` | `blend --name f2b --sources stack:l1_v2 run:vit/f_dinov2_l14_448 run:vit/f_dinov2_l14_crops` | 1 min |
| 14 | `full_f1` | `train --run f_dinov2_l14_448 --full` | 85 min |
| 15 | `predict_full_f1` | `predict --run f_dinov2_l14_448 --full` | 10 min |
| 16 | `full_f2` | `train --run f_dinov2_l14_crops --full` | 45 min |
| 17 | `predict_full_f2` | `predict --run f_dinov2_l14_crops --full` | 3 min |
| 18 | `blend_h2` | `blend --name h2 --vs blend:f2b --sources stack:l1_v2 run:vit/f_dinov2_l14_448@full run:vit/f_dinov2_l14_crops@full` | 1 min |

Things to know when reading the logs:

- **Prediction sources.** The `stack` and `blend` commands combine saved predictions, named as `probe:<features>`, `det` (the detector numbers), `stack:<name>`, `run:vit/<run>` (add `@full` for the 100%-data model) and `blend:<name>`.
- **The blend verdict.** A blend counts as worth a submission only if it lowers the log loss of its reference by at least 0.02 and wins in at least 80% of the site resamples. The reference is set with `--vs`; by default it is the best single source.
- **Why h2 shows no gain.** The 100%-data models have no held-out photos left, so they reuse the fold-0 validation predictions. Step 18 therefore reports "same validation predictions as the reference" instead of a verdict, and only the leaderboard can measure what the extra training data adds.

Common options for every `main.py` command:

- `--device 0` (GPU index, or `cpu` for debugging only).
- `--smoke` (a tiny subset, written to `outputs/smoke/`).
- `--exp <file.yaml>` (start a run from an experiment file) or `--run <name>` (re-open a finished run, e.g. to predict with it or retrain it on 100%).
- `train` also accepts `--epochs` and `--batch-size`.

Other useful commands:

| Command | What it shows |
|---|---|
| `python main.py preview-aug` | a grid of augmented training photos |
| `python main.py detect-report` | how well the detector separates blank from animal photos, per class |
| `python main.py probe-report` | every probe's scores, best first |

## Outputs

```text
outputs/
  detections/          MegaDetector boxes (detections.csv), one row per photo (summary.csv), report
  features/<key>/      frozen DINOv2-L features: train.npy, test.npy + id lists
  probe/<key>/         probe predictions (out-of-fold + test), metrics, head_init.pt for LP-FT
  stack/l1_v2/         level-1 predictions (out-of-fold + test), metrics.json
  vit/<run>/fold0/     best.pt, history.csv, metrics.json, temperature.json, confusion_matrix.png
  vit/<run>/full/      best.pt retrained on 100% of the data, train_full.json
  vit/<run>/           submission.csv (fold-0 model), submission_full.csv (100%-data model)
  blend/<name>/        metrics.json (weights, CV score, bootstrap), predictions, submission.csv
  smoke/               the same layout for --smoke runs
```

## Project layout

```text
main.py                        command line: one sub-command per stage
scripts/run_pipeline.py        runs all 18 steps in order (smoke mode, resume, dry run)
configs/config.yaml            every setting: paths, folds, augmentation, detector, probes, recipe, blend
configs/experiments/           F1 and F2: only the settings each one changes
src/conservision/
  config.py                    typed config loader; unknown keys are rejected
  data.py                      labels, site-grouped folds, test order, smoke subset
  transforms.py, dataset.py    preprocessing, augmentation, box-safe zoom; PyTorch dataset
  detection.py, crops.py       MegaDetector runner and per-photo summary; box -> square close-up
  features/                    frozen feature extraction (FeatureExtractor) and storage (FeatureStore)
  softmax_regression.py        GPU logistic regression used by the probes and the stacker
  probe.py                     linear probes: inner CV for L2, out-of-fold predictions, LP-FT head
  stacking.py                  level-1 stacker
  sources.py                   loads saved predictions by name (probe:, det, stack:, run:, blend:)
  blending.py                  level-2 blend with site-grouped CV and site bootstrap
  models/, trainer.py          fine-tuned timm classifier; training loop (AMP, accumulation, EMA, layer decay)
  calibration.py, evaluator.py temperature scaling; log loss, accuracy, confusion matrix
  submission.py                writes and validates the submission file
  pipeline.py                  connects the stages through files in outputs/
tests/                         103 tests on a fake dataset (no data or GPU needed)
docs/index.html                illustrated guide to the whole project
docs/MODEL_SOURCES.md          licence and training data of each pretrained model
docs/history/                  development plans, kept as a record
```

## Competition rules and pretrained models

- **No external data.** Only the competition's photos and labels are used for training.
- **Pretrained models** must be "publicly available freely and openly without any use of challenge data". DINOv2 (Apache-2.0, trained on the LVD-142M web image set) meets this.
  - ⚠️ MegaDetector is public and free, but it is not confirmed that its training data excludes Taï National Park photos.
  - Read [docs/MODEL_SOURCES.md](docs/MODEL_SOURCES.md) before you submit with it.
- **Each test photo is processed on its own.** A test photo's prediction depends only on that photo: every model, the stacker and the blend are applied to each photo separately, and their weights are fitted on training photos only.

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA is not available to PyTorch` | Reinstall PyTorch from the CUDA index (step 2), then check with the `python -c` line. |
| `CUDA out of memory` | In `configs/config.yaml`, halve `vit.batch_size` and double `vit.accum_steps` (same effective batch), or lower a backbone's `batch_size` under `features`. Close other programs that use the GPU. |
| A step failed | The runner prints the command to resume: `python scripts\run_pipeline.py --from <step>`. |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Harmless. Set `HF_TOKEN` only if downloads are rate-limited. |
| `No probe results ...`, `... missing. Run predict ... first` | An earlier step has not run yet. The message names the command to run; or use the runner, which keeps the order. |
