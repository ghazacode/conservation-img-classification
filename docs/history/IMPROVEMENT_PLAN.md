# Improvement Plan: ConvNeXt and YOLO26 (after the first fold-0 run)

Status: **implemented (code + experiment files); fold-0 experiment runs pending.** Each step is a small, separate experiment that is scored on fold 0 by **calibrated log loss**, the competition metric. See section 8 for how to run it.

---

## 1. Where we are (fold 0, 3,183 validation images from held-out sites)

| Model | Raw log loss | Calibrated | Accuracy | Temperature | Best epoch |
|---|---|---|---|---|---|
| ConvNeXt-Tiny @384 | 1.137 | **1.124** | 0.617 | 1.17 | 4 of 8 (early stop) |
| YOLO26s-cls @320 | 1.861 | 1.394 | 0.520 | 2.67 | 14 of 24 (early stop) |
| 50/50 ensemble | – | 1.148 | 0.625 | – | – |

### What the run tells us

**ConvNeXt overfits early.**
- Validation loss is best at epoch 4 (1.185 without TTA) and climbs to 1.50 by epoch 8, while training loss keeps falling (0.85 → 0.63).
- The cosine schedule was built for 15 epochs, so the learning rate was still at ~90% of its peak at the best epoch. The model never got the low-LR "settling" phase.
- Validation loss jumps from epoch to epoch (1.32 → 1.39 → 1.31 → 1.19). The weights are noisy, a sign that averaging them would help.

**YOLO26 is badly overconfident on new sites.**
- Training loss 0.28 against validation log loss 1.86, and T = 2.67, means its probabilities are far too sharp.
- Ultralytics picks `best.pt` by **top-1 accuracy**, not log loss, so the selected checkpoint may not be the best one for our metric.
- Top-1 accuracy swings between 0.44 and 0.51 from epoch to epoch, so the "best" epoch is partly luck.
- It trains at 320 px, which is small for rodents and birds that cover a few dozen pixels.

**Per-class weak spots (ConvNeXt):**

| Class | Weak point | Value |
|---|---|---|
| blank | precision | 0.41 (animals predicted as blank and vice versa) |
| hog | recall | 0.41 (smallest class, 978 training images) |
| bird | recall | 0.40 |
| rodent | recall | 0.47 |

Small or partly hidden animals are the main source of errors.

**The 50/50 ensemble is worse than ConvNeXt alone** because YOLO is much weaker. The ensemble only pays off when its weight is tuned, or when the YOLO gap closes.

> Noise warning: fold 0 holds about 30 sites. A difference under ~0.02 in log loss can be site noise. Confirm any gain of that size on a second fold before keeping it.

---

## 2. Groundwork (do first, both models)

| # | Change | Why |
|---|---|---|
| G1 | Add `--run-name` (e.g. `convnext_ema`) so each experiment writes to `outputs/<model>/<run-name>/fold<k>/` | Today every run overwrites `outputs/<model>/fold0/`, so experiments can't be compared |
| G2 | Append one row per run to `outputs/experiments.csv` (run name, key settings, raw/calibrated log loss, accuracy, best epoch, minutes) | Keeps a single record of what was tried |
| G3 | `compare` accepts run names, and ensemble weights are tuned on out-of-fold predictions instead of a fixed 50/50 | A weighted ensemble can never be worse than its best member on the data it was tuned on |

---

## 3. ConvNeXt plan (main model)

Target: calibrated log loss **≤ 1.00 on fold 0**, then a 5-fold average.

### Phase C1: fix the training dynamics (cheap, high confidence)

| # | Change | Config / code | Expected effect |
|---|---|---|---|
| C1.1 | **Weight EMA** (`timm.utils.ModelEmaV3`, decay ≈ 0.999), validating and saving the EMA weights | new `ema_decay` in `convnext` | Smooths the noisy validation curve; usually the single biggest cheap gain for log loss |
| C1.2 | **Shorter schedule** so the LR actually decays: `epochs: 8`, `warmup_epochs: 1` | config | The best epoch lands in the low-LR phase instead of at 90% LR |
| C1.3 | **Lower LR, smaller head multiplier**: `lr: 1.0e-4`, `head_lr_mult: 5` | config | Less destructive fine-tuning of the in22k features |
| C1.4 | **Layer-wise LR decay** (≈ 0.8 per stage), earliest stages learn slowest | trainer param groups | Keeps generic low-level features, which transfer better to unseen sites |

Run C1.1 alone first, then C1.2+C1.3 together, then C1.4. About 30–35 min each.

### Phase C2: regularise against site overfitting

| # | Change | Why |
|---|---|---|
| C2.1 | **Mixup / CutMix** (`timm.data.Mixup`, mixup α 0.2, cutmix α 1.0, prob 0.5) with soft-target cross-entropy | The strongest known fix for overconfidence, and it directly reduces log loss |
| C2.2 | `drop_path_rate: 0.2` | More regularisation in the backbone |
| C2.3 | Lower `label_smoothing` to 0 when Mixup is on | The two overlap; temperature scaling handles the rest |

### Phase C3: help the small-animal classes

| # | Change | Cost |
|---|---|---|
| C3.1 | **Resolution 448** with `grad_checkpointing: true` and batch 12 × accum 3, staying under 6 GB | ~1.4× slower per epoch |
| C3.2 | Raise `rrc_scale_min` from 0.4 to 0.6 | Random crops at 0.4 can cut a small rodent out of the frame while keeping its label |
| C3.3 | Optional: `class_sample_weights: {hog: 1.5}` | Only if hog recall stays below ~0.5 after C1–C2 |

### Phase C4: bigger or better-matched backbone (only after C1–C3)

| Option | Notes |
|---|---|
| `convnext_small.fb_in22k_ft_in1k` @384 | ~2× the cost of Tiny; needs grad checkpointing on 6 GB |
| `eva02_small_patch14_336.mim_in22k_ft_in1k` | A strong small ViT; worth one trial |
| Camera-trap-pretrained detector crops (MegaDetector) | Crop the detected animal and classify the crop, alongside the full frame. Biggest potential gain for rodent, bird and blank, but it is a new pipeline stage (detection pass over ~21k images). Treat as a separate project phase |

### Phase C5: final model

- Train **all 5 folds** with the winning settings (≈ 30–40 min per fold).
- Fit **one temperature on the combined out-of-fold predictions** instead of one per fold. It is more stable.
- Average the 5 fold models on the test set, with flip TTA.

---

## 4. YOLO26 plan (secondary model)

Target: calibrated log loss **≤ 1.20**. YOLO only earns a place in the ensemble if it gets close to ConvNeXt; otherwise ship ConvNeXt alone.

### Phase Y1: select checkpoints by our metric

| # | Change | Why |
|---|---|---|
| Y1.1 | Set `save_period: 1` so Ultralytics saves every epoch, then score each saved epoch with **our** log loss (with TTA) and keep the best | Ultralytics picks by top-1 accuracy; our metric is log loss. This alone may move 1.39 noticeably |
| Y1.2 | Delete the per-epoch weights after selection | Each checkpoint is ~11 MB, so 40 epochs is ~450 MB |

### Phase Y2: reduce overconfidence and overfitting

| # | Change | Config (`yolo.train_args`) |
|---|---|---|
| Y2.1 | Lower LR and fewer epochs | `lr0: 0.0002`, `epochs: 25`, `patience: 8` |
| Y2.2 | Stronger dropout | `dropout: 0.3` |
| Y2.3 | Stronger scale augmentation | `scale: 0.6` |

Ultralytics classification doesn't support Mixup/CutMix or label smoothing, so temperature scaling stays essential for this model.

### Phase Y3: resolution and size

| # | Change | VRAM estimate on 6 GB |
|---|---|---|
| Y3.1 | `imgsz: 416` (pre-squared data is already 448, so no re-export needed), `batch: 32` | ~4 GB |
| Y3.2 | Then `model: yolo26m-cls.pt`, `imgsz: 384`, `batch: 32` | ~4.5–5 GB |

### Decision gate

After Y1–Y3, if YOLO's calibrated log loss is still above ~1.20, **drop it from the submission** and keep it in the README as a documented baseline. Run the 5-fold training only if it passes the gate.

---

## 5. Ensemble plan

1. Average **logits after per-model temperature scaling**, or probabilities, whichever scores better on out-of-fold data.
2. Tune the weight `w` (ConvNeXt) / `1 − w` (YOLO) on out-of-fold predictions over a grid of 0.0–1.0 in 0.05 steps.
3. Use the ensemble only if it beats ConvNeXt alone by more than ~0.01 on out-of-fold data.

---

## 6. Order of work and time budget (RTX 3060 Laptop)

| Step | What | Approx. time |
|---|---|---|
| 1 | Groundwork G1–G3 (code) | – |
| 2 | ConvNeXt C1.1 (EMA) | 35 min |
| 3 | ConvNeXt C1.2–C1.4 | 2 × 35 min |
| 4 | YOLO Y1 (re-run with `save_period: 1`) | 20 min |
| 5 | ConvNeXt C2 (Mixup) | 35 min |
| 6 | YOLO Y2 + Y3 | 2 × 25 min |
| 7 | ConvNeXt C3 (448 px) | 50 min |
| 8 | Decision: YOLO gate, ensemble weight | – |
| 9 | 5-fold training of the final setup(s) | 3–4 h ConvNeXt, ~2 h YOLO |
| 10 | Predict, validate the submission, fill in the README results | 10 min |

Phase C4 (bigger backbone / MegaDetector crops) is optional and only worth it once steps 1–9 have plateaued.

---

## 7. Rules for every experiment

- Change **one idea at a time**, except where the plan groups changes on purpose.
- Keep the same seed and the same fold split (`folds.csv`), so differences come from the change.
- Compare by **calibrated** log loss; record raw log loss, accuracy and temperature too.
- A gain under ~0.02 counts only if it repeats on a second fold.
- Never tune on the test set; it has no labels, and the 51 test sites are all unseen.

---

## 8. How it is implemented and how to run it

### Experiment files

Every step is a small YAML file in `configs/experiments/` that holds **only the keys it changes** from `configs/config.yaml`. The file name becomes the run name, and results go to `outputs/<model>/<run>/fold<k>/`.

The ConvNeXt and YOLO files are **cumulative**: each one keeps the previous step's changes and adds the next. If a step turns out worse, remove its keys from the later files before the 5-fold run.

| File | Plan step | Changes |
|---|---|---|
| `c1_ema` | C1.1 | `ema_decay: 0.999` |
| `c1_schedule` | C1.2–C1.3 | + `epochs: 8`, `lr: 1e-4`, `head_lr_mult: 5` |
| `c1_llrd` | C1.4 | + `layer_decay: 0.8` (stem 0.33×, stage 1 0.41×, … stage 4 0.8×) |
| `c2_mixup` | C2 | + Mixup 0.2 / CutMix 1.0 (p 0.5), `drop_path_rate: 0.2`, `label_smoothing: 0`, 10 epochs |
| `c3_448` | C3.1–C3.2 | + 448 px, grad checkpointing, batch 12 × 3, `rrc_scale_min: 0.6` |
| `y1_select` | Y1 | `select_by_log_loss: true` (save every epoch, keep the lowest val log loss) |
| `y2_reg` | Y2 | + `lr0 0.0002`, 25 epochs, patience 8, dropout 0.3, scale 0.6 |
| `y3_416` | Y3.1 | + `imgsz 416`, batch 32 |
| `y3_medium` | Y3.2 | y2_reg + `yolo26m-cls.pt` at 384, batch 32 |

C3.3 (oversampling hog) and C4 (bigger backbone or MegaDetector crops) are not queued; they are decided after these results.

### Commands (Windows cmd, project folder)

```bat
:: whole fold-0 queue (~5-6 h, restartable: finished runs are skipped)
python scripts\run_experiments.py

:: or one experiment
python main.py train --model convnext --fold 0 --device 0 --exp configs\experiments\c1_ema.yaml

:: table of every run + tuned ensemble (writes outputs\ensemble\ensemble.json)
python main.py compare --fold 0

:: final: 5 folds of the winner, then predict with the shared OOF temperature
python main.py train   --model convnext --all-folds --device 0 --exp configs\experiments\c3_448.yaml
python main.py predict --model convnext --run c3_448 --device 0
python main.py predict --model ensemble --device 0
```

### What each groundwork item became

- **G1:** `--exp` / `--run` options, one folder per run, plus `experiment.yaml` in each run folder so `predict --run` rebuilds the same settings.
- **G2:** `outputs/experiments.csv`, with one row per trained or evaluated fold: run, best epoch, minutes, raw and calibrated log loss, accuracy, temperature and the changed keys. Per-run console logs from the queue go to `outputs/logs/`.
- **G3:** `compare` tunes the weight (0–1 in 0.05 steps) and the averaging mode (probabilities or log-probabilities) on every fold both runs share. It prints whether the gain over the best single model is above 0.01 and saves the choice to `outputs/ensemble/ensemble.json`, which `predict --model ensemble` uses.
- **C5:** with `--all-folds`, one temperature is fitted on all out-of-fold logits (`temperature_oof.json`), and `predict` uses it when averaging those folds.
- The first run's results were moved to `outputs/<model>/baseline/fold0/`, and the old comparison table to `outputs/compare_fold0_first_run.csv`.
