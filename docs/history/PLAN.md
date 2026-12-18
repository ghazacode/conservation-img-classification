# Implementation Plan — Conser-vision Camera-Trap Image Classification

## 1. Problem summary

| Item | Detail |
|---|---|
| Task | Single-label, 8-class image classification of camera-trap photos (Taï National Park) |
| Classes | `antelope_duiker, bird, blank, civet_genet, hog, leopard, monkey_prosimian, rodent` (column order of `submission_format.csv`) |
| Train | 16,488 images in `train_features/`, labels in `train_labels.csv` (one-hot), site in `train_features.csv` |
| Test | 4,464 images in `test_features/`, ids in `submission_format.csv` / `test_features.csv` |
| Metric | Multi-class **log loss** (lower is better), so probabilities must be well calibrated, not just correct |
| Output | `submission.csv`: `id` + 8 probability columns, rows sum to 1, same id order as `submission_format.csv` |
| Rule | No external data; publicly available pretrained models are allowed |

### Findings from the data
- **Class balance:** monkey 2492, duiker 2474, civet 2423, leopard 2254, blank 2213, rodent 2013, bird 1641, **hog 978** (minority).
- **Domain shift:** 148 train sites and 51 test sites, **0 overlap**. Validation must be **site-grouped**; a random split would overstate the score.
- **Image variety:** mixed resolutions (640×360, 960×540, 360×240, 160×120…), day colour and **night IR greyscale**, blur, over-exposure, animals close-up or far away.
- **Info bar:** most frames have a brand/timestamp bar at the bottom. It is a camera/site shortcut, not animal information, so it gets cropped off.
- **Hardware:** RTX 3060 Laptop, 6 GB VRAM. Use mixed precision (AMP) with moderate batch sizes.

## 2. Model choice and recommendation

### Option A: Ultralytics YOLO26-cls (your proposal)
- ✅ Very little code, fast training, built-in augmentation, easy export.
- ⚠️ The pretrained cls backbones are tuned for ImageNet at 224 px and are fairly light. Small or far-away animals lose detail at that size, so we train at **320 px** (section 13).
- ⚠️ Augmentation can only be changed through Ultralytics hyperparameters (`hsv_*`, `fliplr`, `scale`, `erasing`, `auto_augment`). Custom steps such as IR-greyscale simulation or info-bar cropping need preprocessing done beforehand or a custom trainer.
- ⚠️ It optimises top-1 accuracy, and we can't control the loss or calibration in its loop.

### Option B (recommended main model): fine-tuned ConvNeXt via `timm` in a custom PyTorch loop
- Backbone: **`convnext_tiny.fb_in22k_ft_in1k`** (ImageNet-22k pretrained, ~28M params, fits 6 GB at 384 px with AMP). Swappable in config for `efficientnet_v2_s` or `convnext_small`.
- ✅ Full control over the transform pipeline (section 4), the loss, the sampler, early stopping **on validation log loss**, and calibration.
- ✅ 22k-class pretraining tends to transfer better to unfamiliar domains, which matters with unseen test sites.
- ✅ Post-hoc **temperature scaling** and **test-time augmentation (TTA)** reduce log loss directly.

### Plan
Build **both** behind one common `BaseClassifier` interface and evaluate them on the **same site-grouped validation fold**. Report log loss, accuracy and a confusion matrix for each, and submit the best one, or a probability average of both if that scores better. This keeps your YOLO26 idea and gives a fair comparison, which also reads well as a portfolio piece.

*Optional stretch (not in scope unless you ask):* crop animals first with MegaDetector, then classify the crops. It often helps for camera traps, but adds a heavy dependency and needs a check that its training data doesn't overlap this challenge.

## 3. Project structure (OOP)

```
ImageClassification-ConservationAnimal/
├── configs/
│   └── config.yaml              # all paths and hyperparameters in one place
├── src/conservision/
│   ├── __init__.py
│   ├── config.py                # Config dataclass: loads and validates YAML
│   ├── data.py                  # DataManager: loads CSVs, merges labels+sites, site-grouped folds
│   ├── transforms.py            # ImageTransformFactory: train / eval / TTA pipelines, info-bar crop
│   ├── dataset.py               # CameraTrapDataset (torch Dataset)
│   ├── models/
│   │   ├── base.py              # BaseClassifier (abstract): fit / predict_proba / save / load
│   │   ├── timm_classifier.py   # TimmClassifier: ConvNeXt fine-tuning (Option B)
│   │   └── yolo_classifier.py   # YoloClassifier: YOLO26-cls wrapper (Option A)
│   ├── trainer.py               # Trainer: AMP, AdamW, warmup+cosine LR, early stopping on val log loss
│   ├── calibration.py           # TemperatureScaler: fits T on validation logits
│   ├── evaluator.py             # Evaluator: log loss, accuracy, per-class report, confusion matrix plot
│   ├── submission.py            # SubmissionWriter: aligns ids/columns to submission_format, validates
│   └── pipeline.py              # ExperimentPipeline: ties every step together
├── main.py                      # CLI: train / evaluate / predict / compare
├── tests/
│   ├── test_data_split.py       # no site appears in both train and val
│   ├── test_transforms.py       # output shape/dtype, info-bar crop
│   └── test_submission.py       # columns, id order, rows sum to 1, 0 ≤ p ≤ 1
├── outputs/                     # checkpoints, metrics, plots, submission.csv (git-ignored)
├── requirements.txt
└── README.md
```

Every important step (split, augmentation, training step, calibration, submission alignment) gets short `#` comments that say **why** it is there, not just what it does.

## 4. Image transformation and augmentation (step 1 of the pipeline)

**Preprocessing (train and test):**
1. Load as RGB. IR greyscale images become 3-channel, so every image has the same input shape.
2. **Crop the bottom 10% info bar** (brand/timestamp) so the model can't learn camera or site shortcuts. *Measured on 600 images: the orange logo reaches ~6.5% of height on 960×540 frames and ~10% on 640×360 frames, so the first guess of 7% was raised to 10%.*
3. Resize to `img_size` (384 for ConvNeXt, configurable) and normalise with ImageNet mean/std.

**Training augmentation** (torchvision `transforms.v2`, no new dependency). Each one targets a variation seen in the data:

| Augmentation | Why (camera-trap variation it covers) |
|---|---|
| `RandomResizedCrop(scale=0.4–1.0, ratio≈3:4–16:9)` | Animal near or far from the lens, partly out of frame, zoom in/out |
| `RandomHorizontalFlip(p=0.5)` | Animals walk left or right. *No vertical flip*, which would be unrealistic. |
| `RandomAffine(degrees=±10, translate=0.05)` | Slight camera tilt or mounting angle |
| `ColorJitter(brightness, contrast, saturation, hue small)` | Sun vs shade, dawn/dusk, different camera sensors |
| `RandomGrayscale(p≈0.2)` | Simulates night **IR** frames, so day-trained classes still work at night |
| `RandomApply(GaussianBlur)` | Motion blur and out-of-focus animals |
| `RandomAutocontrast` / `RandomEqualize` (low p) | Over-exposed IR flash and very dark frames |
| `RandomErasing(p≈0.25)` (after tensor) | Occlusion by vegetation, so the model doesn't rely on one body part |

**Eval/TTA:** resize + normalise, and TTA = average of the original and its horizontal flip.
**YOLO26 path:** the same preprocessing (info-bar crop) is applied when the ImageFolder dataset is built, and the matching Ultralytics hyperparameters (`fliplr=0.5, hsv_h/s/v, scale, erasing, auto_augment="randaugment"`) are set in config.

A small utility will save an **augmentation preview grid** (`outputs/aug_preview.png`) so you can check the transforms visually.

## 5. Validation strategy
- `StratifiedGroupKFold(n_splits=5, groups=site)`: no site is shared between train and val, and class ratios stay close to the full set.
- **Default run:** fold 0 only, for fast experiments and the model comparison.
- **Final run (optional flag):** train all 5 folds and average their test probabilities. This gives an ensemble, out-of-fold log loss and more stable results.

## 6. Training details (Option B)
- Loss: `CrossEntropyLoss` (light label smoothing 0.05, turned off if it hurts calibration).
- Imbalance: **no** heavy class weights, because they bias probabilities and hurt log loss. A mild `WeightedRandomSampler` for `hog` is available in config, and temperature scaling corrects any calibration drift afterwards.
- Optimiser: AdamW (lr ≈ 2e-4 backbone, higher for the head), weight decay 0.05, 1-epoch warmup then cosine decay.
- ~15 epochs at 384 px with AMP, batch 16 × 2 gradient-accumulation steps (effective batch 32), **early stopping and checkpointing on validation log loss**. *Measured: 3.2 GB peak VRAM.*
- Reproducibility: fixed seeds, config and metrics saved to `outputs/<run_name>/`.

## 7. Evaluation and calibration
- Metrics on the site-held-out fold: **log loss** (primary), accuracy, per-class precision/recall/F1, confusion matrix PNG.
- `TemperatureScaler` fits a single temperature on validation logits and is then applied to test logits.
- Probabilities are clipped to `[1e-6, 1-1e-6]` and renormalised, which guards against log-loss blow-ups.
- `compare` command: side-by-side table of YOLO26-cls vs ConvNeXt (and their average).

## 8. Submission
`SubmissionWriter` reads `submission_format.csv`, reindexes predictions to **exactly its id order and column order**, checks for NaNs, the 0–1 range and row sums = 1 (±1e-6), and writes `outputs/<run_name>/submission.csv`.

## 9. CLI usage (planned)
All training and inference runs on the GPU (`--device 0` = RTX 3060). See section 13 for the full Windows cmd sequence.
```bash
python main.py prepare-yolo --fold 0                  # build the YOLO ImageFolder dataset (site split + info-bar crop)
python main.py train    --model yolo26   --fold 0 --device 0
python main.py train    --model convnext --fold 0 --device 0
python main.py evaluate --model yolo26   --fold 0     # log loss, confusion matrix, temperature scaling
python main.py compare                                # metrics table for both
python main.py predict  --model convnext --device 0   # writes submission.csv
python main.py train    --model convnext --all-folds --device 0   # optional final ensemble
```

## 10. Dependencies
Already installed: `torch 2.14+cu126` (CUDA confirmed: `torch.cuda.is_available() == True`), `torchvision 0.29+cu126`, `ultralytics 8.4`, `pandas`, `Pillow`.
**To add:** `timm`, `scikit-learn` (if missing), `matplotlib`, `pyyaml`, `pytest`, listed in `requirements.txt`.
⚠️ `requirements.txt` will **not** list `torch`/`torchvision`. A plain `pip install torch` could replace the CUDA build with the CPU build. The README will document the CUDA install line for a fresh machine instead (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`).

## 11. Implementation order
1. Config + DataManager + site-grouped split (+ test: no site leakage)
2. Transform factory + dataset + augmentation preview (+ tests)
3. BaseClassifier, TimmClassifier, Trainer, Evaluator
4. TemperatureScaler + SubmissionWriter (+ submission format test)
5. YoloClassifier (`prepare-yolo` ImageFolder export + Ultralytics training on CUDA + probability extraction)
6. Pipeline + CLI, then a short smoke run (1 epoch, small subset) to check the whole flow end to end
7. README with results table

## 12. Time and resource expectations
*Measured on the RTX 3060 Laptop (speed check):* ConvNeXt-Tiny @384 trains at **67 img/s** and is GPU-bound (the 4-worker loader delivers 126 img/s). That is ≈ 3.3 min training + ~0.5 min validation per epoch, so 15 epochs ≈ **55 min per fold**. Windows adds ~27 s per loader at start-up while it spawns the worker processes. YOLO26s-cls @320 is noticeably faster. Predicting the 4,464 test images with TTA takes ~2 min (ConvNeXt) and ~40 s (YOLO26). The full 5-fold run is a few hours, which is why it is optional.

**YOLO squaring:** Ultralytics' val/predict transform resizes the short side and then centre-crops a square, which would cut animals off the edges of 16:9 frames. So `prepare-yolo` saves info-bar-cropped images squashed to a 448×448 square (`yolo.prep_size`), and test images get the same treatment at prediction time.

## 13. GPU execution (CUDA) and YOLO26-cls configuration for the RTX 3060 Laptop (6 GB)

### 13.1 How the code uses CUDA
- Device comes from config/CLI (`device: 0`). The code checks `torch.cuda.is_available()` at start-up, logs the GPU name and VRAM, and **stops with a clear error** if CUDA isn't available. A slow CPU fallback won't kick in silently.
- **Mixed precision (AMP, fp16)** is on for both models. It roughly halves activation memory and uses the 3060's Tensor Cores.
- `torch.backends.cudnn.benchmark = True` (fixed input size, so cuDNN picks the fastest kernels), `pin_memory=True`, `persistent_workers=True`.
- **Windows note:** DataLoader workers start new processes on Windows, so `main.py` keeps all code behind `if __name__ == "__main__":` (otherwise training hangs or crashes on start-up).
- Inference (`predict`) also runs on CUDA with `half=True` and a larger batch, since no gradients are stored.

### 13.2 Ultralytics dataset layout (built by `prepare-yolo`)
Ultralytics classification needs an ImageFolder tree. `prepare-yolo --fold 0` uses the same site-grouped split as the ConvNeXt path and saves **info-bar-cropped** copies:
```
data/yolo_fold0/
├── train/<class_name>/*.jpg   # 7 classes + blank = 8 folders
└── val/<class_name>/*.jpg     # held-out sites only
```

### 13.3 Model size vs VRAM (6 GB, AMP on)
These are starting points. Real usage depends on the driver and on Windows reserving about 0.5–1 GB for the display. The smoke run will confirm with `nvidia-smi`, and if you hit **CUDA out of memory**, halve `batch` first.

| Model | imgsz | batch | Expected VRAM | Use |
|---|---|---|---|---|
| `yolo26n-cls.pt` | 384 | 128 | ~3–4 GB | Quick baseline / pipeline check |
| **`yolo26s-cls.pt`** | **320** | **64** | **~3.5–4.5 GB** | **Recommended default:** good accuracy/speed balance with headroom |
| `yolo26m-cls.pt` | 320 | 32 | ~4–5 GB | Step up if `s` underfits |
| `yolo26l-cls.pt` | 288 | 24 | ~5–5.5 GB | Upper limit for 6 GB, slow on a laptop |

Alternative: `batch=0.70` makes Ultralytics AutoBatch pick the largest batch that uses ~70% of VRAM.

### 13.4 Recommended YOLO26-cls configuration (`configs/config.yaml` → `yolo:` block)
*As implemented:* these settings live under `yolo.train_args`. The pipeline sets `data`, `device`, `project` and `name` per fold, and pretrained weights download to `weights/`.
```yaml
yolo:
  model: yolo26s-cls.pt        # pretrained ImageNet weights, downloaded on first run
  data: data/yolo_fold0        # built by `python main.py prepare-yolo --fold 0`
  device: 0                    # CUDA GPU 0 = RTX 3060 Laptop
  epochs: 40
  patience: 10                 # early stop if val metric stalls for 10 epochs
  imgsz: 320                   # more detail than 224 for small/far animals; fits 6 GB
  batch: 64                    # halve to 32 on "CUDA out of memory"
  workers: 4                   # laptop CPU + Windows: 4 is a safe start (try 6 if GPU util < 80%)
  amp: true                    # fp16 mixed precision: less VRAM, faster on Tensor Cores
  cache: false                 # 13k images in RAM at 320 px is heavy for a laptop; "disk" is the faster alternative
  optimizer: AdamW             # explicit choice ("auto" would override lr0)
  lr0: 0.0005                  # low LR for fine-tuning pretrained weights
  lrf: 0.01                    # final LR = lr0 * lrf
  cos_lr: true                 # cosine decay, smooth convergence
  warmup_epochs: 2
  weight_decay: 0.0005
  dropout: 0.2                 # classifier-head dropout, helps generalise to unseen sites
  # --- augmentation (mirrors the transforms in section 4) ---
  hsv_h: 0.015                 # small hue shift (sensor differences)
  hsv_s: 0.5                   # saturation: colour vs washed-out / IR frames
  hsv_v: 0.4                   # brightness: day / shade / night flash
  fliplr: 0.5                  # animals face either direction
  flipud: 0.0                  # no upside-down animals
  scale: 0.5                   # RandomResizedCrop scale range (0.5, 1.0): near/far animals
  erasing: 0.25                # random erasing: occlusion by vegetation
  auto_augment: randaugment    # extra photometric/geometric variety
  seed: 42
  deterministic: false         # true is reproducible but slower on CUDA
  plots: true
  project: outputs/yolo
  name: yolo26s_cls_fold0
```
Ultralytics picks `best.pt` by accuracy. Afterwards our `Evaluator` computes **log loss** on the val fold from `best.pt` probabilities and fits the `TemperatureScaler`, so YOLO and ConvNeXt are compared on the competition metric.

### 13.5 Full Windows cmd commands (run later, after implementation)
Open **cmd.exe** (Command Prompt). Before a long run: plug the laptop into power, set the Windows power mode to *Best performance*, and close other GPU-heavy apps.

```bat
:: 0. Go to the project folder
cd /d "<path to the project folder>"

:: 1. Confirm PyTorch sees the RTX 3060 through CUDA (expect: True | NVIDIA GeForce RTX 3060 Laptop GPU)
python -c "import torch; print(torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"

:: 2. Install the remaining dependencies (does not touch the CUDA torch build)
pip install -r requirements.txt

:: 3. Build the site-grouped, info-bar-cropped YOLO dataset for fold 0
python main.py prepare-yolo --fold 0

:: 4a. Train YOLO26s-cls on the GPU via the project CLI (reads the yolo: block in configs/config.yaml)
python main.py train --model yolo26 --fold 0 --device 0

:: 4b. ...or the identical run straight from the Ultralytics CLI (one line)
yolo classify train model=yolo26s-cls.pt data="data/yolo_fold0" device=0 epochs=40 patience=10 imgsz=320 batch=64 workers=4 amp=True cache=False optimizer=AdamW lr0=0.0005 lrf=0.01 cos_lr=True warmup_epochs=2 weight_decay=0.0005 dropout=0.2 hsv_h=0.015 hsv_s=0.5 hsv_v=0.4 fliplr=0.5 flipud=0.0 scale=0.5 erasing=0.25 auto_augment=randaugment seed=42 deterministic=False plots=True project=outputs/yolo name=yolo26s_cls_fold0

:: 5. Evaluate on held-out sites: log loss, accuracy, confusion matrix, temperature scaling
python main.py evaluate --model yolo26 --fold 0

:: 6. Predict test images on the GPU and write the submission CSV
python main.py predict --model yolo26 --device 0

:: (Recommended model) ConvNeXt-Tiny on the GPU, then compare both
python main.py train --model convnext --fold 0 --device 0
python main.py compare
```

Watch GPU usage in a **second** cmd window while training:
```bat
nvidia-smi -l 5
```
What to look for: memory used under ~5.5 GB and GPU utilisation mostly above 80%. If utilisation is low, the data loader is the bottleneck: raise `workers` or set `cache=disk`.

**If you get `CUDA out of memory`:** `batch=32` → still failing: `imgsz=288` → still failing: switch to `yolo26n-cls.pt`.
