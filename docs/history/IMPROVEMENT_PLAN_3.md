# Improvement Plan 3: Fine-Tune at 448 px and a Two-Level Ensemble

**Status:** approved and implemented (code, tests, smoke runs). You start the long runs in Command Prompt; section 11 lists every command, and section 14 records what changed during implementation.

**Goal:** improve the public log loss from **0.7136 (rank #22)** to **0.65 or lower**. A score of **0.60 or lower** (around #12 on today's leaderboard) is the stretch goal.

**How the numbers were produced:** every number marked *measured* comes from the existing outputs or from short benchmarks on your GPU (RTX 3060 Laptop, 6 GB). Numbers marked *est.* are estimates.

---

## 1. Where we are

### 1.1 Public scores

| # | Submission | Public log loss |
|---|---|---|
| 1 | ConvNeXt-T fine-tune (`c1_ema`) | 1.0613 |
| 2 | DINOv2-L probe, 224 px | 0.9248 |
| 3 | Stack `full_crops_det`: DINOv2-L probes (448 px + detector crops) + MegaDetector numbers | 0.7316 |
| 4 | Stack `ft_l14_stack`: submission 3's sources + DINOv2-L fine-tuned at 224 px | **0.7136** (#22) |

### 1.2 Offline scores on the same 3,183 images (fold 0, 28 camera sites)

The fine-tuned model has predictions only for fold 0. This is therefore the only image set on which every model can be compared directly (*measured*):

| Model or ensemble | Fold-0 log loss |
|---|---|
| DINOv2-L probe, 224 px | 0.9936 |
| DINOv2-L fine-tuned, 224 px (`b_dinov2_l14`) | 0.8635 |
| DINOv2-L probe on detector crops, 224 px | 0.8408 |
| DINOv2-L probe, 448 px | 0.8327 |
| Stack `ft_l14_stack` (flat stack, fitted on these 3,183 images) | 0.7917 |
| Stack `full_crops_det` (fitted on all 16,488 images) | 0.7538 |
| **Two-level blend: `full_crops_det` × fine-tuned 224 px model (2 fitted numbers)** | **0.7503** |

On all 16,488 training images, `full_crops_det` has an out-of-fold (OOF) log loss of 0.7139.

### 1.3 What these numbers tell us

1. **Fine-tuning helps.** At 224 px it lowered the probe's loss by 0.13 (0.994 → 0.864).
2. **Resolution helps even more.** The 448 px probe beats the 224 px probe by 0.16. No model has been *fine-tuned* at 448 px yet, so that is the obvious next step.
3. **The flat stack overfits.** `ft_l14_stack` fits about 240 numbers on only 3,183 images from 28 sites. Offline, it does worse than `full_crops_det`. A two-level design that fits only 2 numbers on those images does better (0.7503).
4. **The offline check is noisy.** Offline, `full_crops_det` beat `ft_l14_stack` by 0.04, but on the public leaderboard it lost by 0.018. With only 28 sites, offline differences below about 0.02 are unreliable. Section 5.3 adds a site bootstrap so every comparison also reports how sure we can be.

---

## 2. Where the remaining loss comes from

All numbers in this section use the `full_crops_det` OOF predictions on all 16,488 training images (*measured*).

### 2.1 By true class

| True class | Images | Mean loss per image | Share of total loss |
|---|---|---|---|
| blank | 2,213 | 0.90 | 16.9% |
| rodent | 2,013 | 0.94 | 16.1% |
| leopard | 2,254 | 0.80 | 15.3% |
| antelope_duiker | 2,474 | 0.64 | 13.5% |
| bird | 1,641 | 0.88 | 12.2% |
| monkey_prosimian | 2,492 | 0.54 | 11.4% |
| civet_genet | 2,423 | 0.37 | 7.6% |
| hog | 978 | 0.84 | 7.0% |

### 2.2 The most costly mistakes

| True class → predicted | Share of total loss |
|---|---|
| rodent → blank | 6.7% |
| bird → blank | 5.7% |
| leopard → blank | 4.9% |
| antelope_duiker → blank | 4.3% |
| monkey_prosimian → blank | 4.0% |
| civet_genet → rodent | 3.2% |
| blank → rodent | 2.7% |
| leopard → antelope_duiker | 2.4% |
| leopard → hog | 2.3% |
| blank → leopard | 2.1% |

**Animal photos predicted as "blank" account for about 26% of all loss.** That is the single biggest error type.

### 2.3 Did MegaDetector find the animal?

| Group (box confidence ≥ 0.2 counts as "found") | Images | Mean loss | Share of total loss |
|---|---|---|---|
| Animal, MegaDetector found it | 10,592 | 0.40 | 35.6% |
| **Animal, MegaDetector missed it** | **3,683** | **1.52** | **47.5%** |
| Blank, MegaDetector quiet | 2,014 | 0.74 | 12.6% |
| Blank, MegaDetector fired anyway | 199 | 2.57 | 4.3% |

For the animals it found, the small boxes cost the most. The smallest third have a mean loss of 0.55; the medium and large thirds have 0.29 and 0.35.

**Key finding:** the 26% of animal photos that MegaDetector misses cause **47.5% of all loss**. These are small, dark, blurred or half-hidden animals. Detector crops can't help with them, because without a box the "crop" is just the whole frame. Only a model that looks more closely at the full frame can.

Lowering the detector threshold doesn't fix this. 13.4% of animal photos have only a weak box (confidence 0.05–0.2), but so do 21.9% of blank photos. Another 12.4% of animal photos have no box at all.

### 2.4 Image sizes

In a sample of 400 training images, 54% are 640 px wide (640×360 or 640×335), 39% are 960 px wide and 7% are smaller. Squeezing a 640 px photo down to 224 px throws away most of its detail. At 448 px, a model sees the common 640 px photos at close to full resolution.

### 2.5 A cause of errors we can fix in training

Training augmentation currently zooms into a random 40–100% of the frame (`RandomResizedCrop`). A rodent covers about 2% of the frame (median box), so some zoomed crops cut it out completely. The model is then taught that an empty-looking picture is a rodent. That blurs the line between blank and animal, which is exactly our biggest error. Section 6.2 fixes this.

---

## 3. Rules check: what is allowed

The official rules ("Entry submissions") say:

> "Participants agree to process each test data sample independently without the use of information from other cases in the test set."

**Not allowed, so not in this plan:**
- Adjusting predictions using other test photos from the same camera site: per-site class priors, averaging over similar photos, per-site background images.
- Pseudo-labelling or any other training on test images.

**Allowed:** anything that predicts one image at a time. That covers bigger or sharper models, fine-tuning on the training data, ensembles, test-time augmentation of the image itself, and running a detector on the same image.

The other rules are unchanged:
- No external data.
- Only public pretrained models (`docs/MODEL_SOURCES.md`).
- The MegaDetector training-data caveat (⚠️) still applies.

We can't tell how the top teams reached 0.37–0.50. Several per-site methods that work well on camera traps are not allowed here. The targets in this plan are what one 6 GB laptop GPU can reach within the rules.

---

## 4. Strategy in one table

| Phase | What | GPU time for you | Expected effect | Gate to continue |
|---|---|---|---|---|
| **E** | Two-level blend (code only) + crop probe at 448 px | ~50 min | est. −0.01 to −0.03 | Blend: gain ≥ 0.02 and ≥ 80% bootstrap wins. Crop probe: full OOF better by ≥ 0.01 |
| **F1** | Fine-tune DINOv2-L at 448 px, box-safe crops, EMA | ~4 h | **est. −0.03 to −0.06** (largest) | Fold-0 log loss ≤ 0.81 |
| **F2** | Fine-tune DINOv2-L on detector crops | ~1 h (224 px) or ~3.5 h (448 px) | est. −0.01 to −0.03 | Fold-0 log loss ≤ 0.82 and blend gain ≥ 0.02 |
| **G** *(optional)* | Probe of DINOv2-giant at 448 px | ~2.5 h | est. 0 to −0.02 | OOF ≤ 0.74 |
| **H** *(optional, last)* | Retrain the best fine-tunes on 100% of the training data | ~4–5 h | est. −0.01 to −0.03 | One public submission decides |

Core path (E + F1 + F2 at 224 px): about 6 hours of GPU time. Everything: about 13–15 hours, spread over 2–3 nights.

---

## 5. Phase E: a two-level ensemble and a 448 px crop probe

### 5.1 Two levels instead of one flat stack

- **Level 1 (as now):** stack the frozen-feature probes and the MegaDetector numbers, fitted on all 16,488 images (148 sites, out-of-fold). The result is one honest probability set per training image, plus test predictions.
- **Level 2 (new):** blend level 1 with the fine-tuned models by weighted geometric mean:

  log p_blend = (w₁ · log p₁ + w₂ · log p₂ + …) / T, then renormalised

  Only the weights w (which sum to 1) and one temperature T are fitted, on the 3,183 fold-0 images. With 2–4 sources that is 2–4 numbers instead of ~240, so the blend can't memorise 28 sites.

Measured on today's models: 0.7503 for the two-level blend vs 0.7917 for the flat stack.

### 5.2 Crop probe at 448 px

The full-frame probe gained 0.16 from 224 → 448 px, but the crop probe still runs at 224 px. Rodents and birds, the most costly animals in section 2.1, should benefit most.

- Run: `phase-a --backbone dinov2_l14_448 --crops` (~50 min, *measured* for the full-frame 448 run: 48 min).
- Gate: a level-1 stack with the 448 px crop probe must improve the full OOF (16,488 images) by ≥ 0.01. The full OOF covers 148 sites, so a 0.01 threshold is reliable there.
- This result also picks the resolution for Phase F2. If the 448 px crop probe beats the 224 px one on fold 0 (0.8408) by ≥ 0.02, F2 uses 448 px; otherwise 224 px.

### 5.3 Site bootstrap: how sure are we?

Every blend report gets an extra line. It resamples the 28 fold-0 sites with replacement 1,000 times and counts how often the new blend beats the reference. Example readout: "gain 0.031, wins in 94% of resamples". **Submit only when the gain is ≥ 0.02 and the blend wins in ≥ 80% of resamples.** This guards against the kind of noise seen in section 1.3, point 4.

### 5.4 Submission E

The two-level blend of today's models needs no training, only the new code. It is the first submission of this plan, and it also tests on the public leaderboard whether the two-level design is better. If it scores worse than 0.7136, I keep both designs and compare them again after Phase F1.

---

## 6. Phase F: fine-tune DINOv2-L at 448 px (the main gain)

### 6.1 Recipe (`configs/experiments/f_dinov2_l14_448.yaml`)

| Setting | `b_dinov2_l14` (done) | `f_dinov2_l14_448` (new) | Why |
|---|---|---|---|
| Image size | 224 | **448** | Small animals (section 2.4) |
| Frozen blocks | 16 of 24 | 16 of 24 | Proven, and fits in memory |
| Batch × accumulation | 8 × 4 | 8 × 4 | Same effective batch of 32 |
| Epochs / patience | 8 / 3 | **6 / 2** | Last run peaked at epoch 5, then overfitted |
| EMA (smoothed weights) | off | **0.999** | Smoother, better-calibrated model. It now fits in memory (6.3) |
| Starting head | probe `dinov2_l14` | probe **`dinov2_l14_448`** | Starts from 0.833 instead of 0.994 |
| Crop augmentation | random 40–100% | **box-safe** (6.2) | Stops cutting animals out of the picture |
| Learning rate / layer decay | 3e-5 / 0.85 | same | Worked last time |

### 6.2 Box-safe crop augmentation

This changes only how training pictures are zoomed:
- **Animal photo, MegaDetector found it (confidence ≥ 0.2):** random zoom as before, but the crop window is moved so the box centre stays inside. If the whole box fits, it stays inside too.
- **Animal photo, no box:** gentle zoom only (80–100% of the frame), because we don't know where the animal is.
- **Blank photo:** unchanged.

Detector boxes are used only during training. Prediction doesn't change. A config switch (`box_safe_crop: false`) turns it off, which gives a model with no MegaDetector dependency at all.

### 6.3 Memory and time (benchmarked on your GPU)

These are short benchmarks with random weights. The 224 px benchmark matches your real run: 9 min/epoch predicted vs 9.5 min real. The extraction benchmark predicted 43 min vs 48 min real.

| Setting | Time per epoch (13.3k images) | Peak GPU memory |
|---|---|---|
| DINOv2-L, 224 px, 16 blocks frozen (done) | 9 min | 2.9 GB |
| **DINOv2-L, 448 px, 16 blocks frozen (F1)** | **32 min** | **3.2 GB** |
| DINOv2-L, 448 px, 12 blocks frozen | 41 min | 4.0 GB |

The EMA copy adds about 1.2 GB, bringing F1 to about 4.4 GB of the 6 GB. Six epochs plus validation take about **3.5–4 hours**. Before you start, I'll run a 20-step memory check with EMA switched on.

### 6.4 F2: fine-tune on detector crops

- Configs: `f_dinov2_l14_crops.yaml` (224 px, ~1 h) or `f_dinov2_l14_crops448.yaml` (448 px, ~3.5 h). The Phase E gate picks which one.
- Starting head: the matching crop probe.
- Why: it gives the ensemble a second, different view of each photo, a close-up of the animal instead of the whole scene. With the probes, combining these two views and the detector numbers gained 0.045.

### 6.5 Gates

- **F1:** fold-0 log loss ≤ **0.81** (448 px probe 0.8327 − 0.02). If it fails, F2 and H are not run with this recipe. Instead I'll suggest a 224 px run (1.5 h) to find out which change caused it.
- **F2:** fold-0 log loss ≤ **0.82** (crop probe 0.8408 − 0.02).
- **Each blend:** gain ≥ 0.02 over the best previous blend, with ≥ 80% bootstrap wins (5.3).

---

## 7. Phase G (optional): DINOv2-giant probe at 448 px

- Model: `vit_giant_patch14_reg4_dinov2.lvd142m`, 1.1 billion parameters. Apache-2.0 licence, same training data as DINOv2-L (LVD-142M).
- Used frozen only. Fine-tuning it would take about 2 hours per epoch.
- Feature extraction takes about **2.5 h** with flip test-time augmentation and peaks at 2.7 GB (*benchmarked*: 207 ms per image).
- Expected effect: going from Base to Large improved our OOF by 0.17. The DINOv2 paper shows much smaller gains from Large to giant on fine-grained natural images, so expect a small gain.
- Gate: OOF ≤ **0.74** (the 448 px DINOv2-L probe has 0.7586) → add it to level 1.

---

## 8. Phase H (optional, last): retrain on 100% of the training data

- **What:** train F1 again, and F2 if it passed, on all 16,488 images (148 sites instead of 118). Training runs for the best epoch count found in Phase F, with no validation set.
- **Why:** 25% more images and 30 more camera sites. Every test site is new, so extra sites help the most.
- **How it fits:** the level-2 weights and temperature still come from the fold-0 run. Only the test predictions come from the 100% model.
- **Catch:** there is no offline score for it, so one public submission decides. If it doesn't help, keep the fold-0 version.
- **Time:** about 3.5–4 h for F1 and about 1 h for F2 at 224 px.

---

## 9. Targets and gates

### 9.1 Expected path (all *est.*, not promises)

Past submissions scored 0.90–0.97 × their fold-0 log loss on the public leaderboard. The public column uses that ratio.

| After | Fold-0 blend log loss | Public log loss |
|---|---|---|
| Today | 0.792 flat / 0.750 two-level (*measured*) | 0.7136 (*measured*) |
| E | 0.73–0.75 | 0.69–0.72 |
| F1 | 0.69–0.72 | 0.64–0.69 |
| F2 | 0.67–0.71 | 0.62–0.67 |
| G + H | 0.01–0.04 lower again | 0.60–0.65 |

### 9.2 All gates

| Gate | Condition | If it fails |
|---|---|---|
| E blend | gain ≥ 0.02, ≥ 80% bootstrap wins | Keep the flat stack too; compare again after F1 |
| E crop probe | full OOF better by ≥ 0.01 | Keep the 224 px crop probe |
| F1 | fold-0 ≤ 0.81 | Stop F; check the recipe with a 224 px run |
| F2 | fold-0 ≤ 0.82 and blend gain ≥ 0.02 | Leave F2 out of the blend |
| G | OOF ≤ 0.74 | Leave the giant probe out |
| H | public score improves | Keep the fold-0 models |

---

## 10. Code plan (same OOP style as now)

| File | Change |
|---|---|
| `src/conservision/sources.py` (new) | `PredictionSources`: one loader for `probe:`, `run:` (`@full` selects the 100%-data test predictions), `stack:` and `det`. Moved out of `stacking.py` so the stacker and the blender share it |
| `src/conservision/stacking.py` | Also saves `oof_predictions.csv` and `test_predictions.csv`, so a stack can feed level 2 |
| `src/conservision/blending.py` (new) | `LogLinearBlender`: weights that sum to 1 plus a temperature, fitted with L-BFGS. `BlendExperiment`: uses the rows all sources share, gives a site-grouped CV score, runs the site bootstrap against the best single source (and against an earlier blend via `--vs`), does the final fit, and writes `submission.csv` + `metrics.json` |
| `src/conservision/transforms.py` | `BoxSafeResizedCrop` (section 6.2) |
| `src/conservision/dataset.py` | Passes each image's box (or none) and whether it shows an animal to the crop |
| `src/conservision/config.py` | `TimmConfig.box_safe_crop`, `box_safe_nobox_min_scale` (0.8). New `BlendConfig`: cv_folds 5, bootstrap 1,000, min_gain 0.02, min_win_rate 0.8 |
| `src/conservision/trainer.py` | Can train without a validation set for a fixed number of epochs (100%-data mode) |
| `src/conservision/pipeline.py`, `main.py` | New `blend` command. `train --run <run> --full` (reuses the run's saved settings and its best epoch count). `predict --full` (writes `submission_full.csv`) |
| `configs/experiments/` | `f_dinov2_l14_448.yaml`, `f_dinov2_l14_crops.yaml`, `f_dinov2_l14_crops448.yaml` |
| `configs/config.yaml` | Backbone `dinov2_g14_448`; `blend` section |
| `tests/test_plan3.py` (new) | The blender recovers a planted mix of weights. Blender CV never puts one site on both sides. A saved stack loads back as a source. A box-safe crop always contains the box centre (checked on random boxes). Animal photos without a box are never zoomed below 80%. 100%-data mode settings validate |
| `docs/` | `MODEL_SOURCES.md`: DINOv2-giant row. `README.md`: results. This plan: implementation notes |

**Checks I run myself (all short):**
- the full test suite
- smoke runs (400 images, 1 epoch) of `blend`, the new `f_` configs and the 100%-data mode
- the 20-step memory check of F1 with EMA on your GPU
- the Phase E blend of today's models, which needs no training, so it's ready to submit

---

## 11. Order of work, time and submissions (3 per day)

**Day 1.** After I finish the code, you run:
```
:: E0 - re-run today's best level-1 stack once so it saves its predictions (~1 min), then blend
python main.py stack --name full_crops_det --device 0 --sources probe:dinov2_l14_448 probe:dinov2_l14_crops det
python main.py blend --name e0 --sources stack:full_crops_det run:vit/b_dinov2_l14
::   -> submission 1: outputs\blend\e0\submission.csv (design test, see 5.4)

:: E1 - crop probe at 448 px (~50 min), new level 1, blend
python main.py phase-a --device 0 --backbone dinov2_l14_448 --crops
python main.py stack --name l1_v2 --device 0 --sources probe:dinov2_l14_448 probe:dinov2_l14_448_crops probe:dinov2_l14_crops det
python main.py blend --name e1 --vs blend:e0 --sources stack:l1_v2 run:vit/b_dinov2_l14
::   -> submission 2 only if the gate passes

:: F1 overnight (~4 h), then predict (~10 min)
python main.py train --model vit --fold 0 --device 0 --exp configs\experiments\f_dinov2_l14_448.yaml
python main.py predict --model vit --run f_dinov2_l14_448 --device 0
```

**Day 2:**
```
python main.py blend --name f1 --vs blend:e1 --sources stack:l1_v2 run:vit/f_dinov2_l14_448 run:vit/b_dinov2_l14
::   -> submit if the gate passes

:: F2 (config chosen by the E1 gate: f_dinov2_l14_crops.yaml or f_dinov2_l14_crops448.yaml)
python main.py train --model vit --fold 0 --device 0 --exp configs\experiments\f_dinov2_l14_crops.yaml
python main.py predict --model vit --run f_dinov2_l14_crops --device 0
python main.py blend --name f2 --vs blend:f1 --sources stack:l1_v2 run:vit/f_dinov2_l14_448 run:vit/f_dinov2_l14_crops run:vit/b_dinov2_l14

:: G overnight (optional, ~2.5 h)
python main.py phase-a --device 0 --backbone dinov2_g14_448
```

**Day 3 (optional):**
```
:: H - same settings, all 16,488 images, best epoch count from fold 0
python main.py train --model vit --run f_dinov2_l14_448 --full --device 0
python main.py predict --model vit --run f_dinov2_l14_448 --full --device 0
python main.py blend --name h1 --sources stack:l1_v2 run:vit/f_dinov2_l14_448@full run:vit/f_dinov2_l14_crops
```

The exact names will be confirmed when the code is done, and I'll give you the final command list then. Keep one submission slot free each day for a retry.

---

## 12. What this plan does not do, and why

| Idea | Why not |
|---|---|
| Per-site tricks (site priors, smoothing over similar photos, per-site backgrounds) | Breaks the rule that each test image is processed on its own (section 3) |
| Pseudo-labelling or training on test images | Same rule |
| External data | Not allowed |
| 5-fold fine-tuning | About 5× the GPU time, and you chose single runs. It would make the blend more reliable; worth revisiting only if time allows |
| Fine-tuning DINOv2-giant | About 3.6× slower than DINOv2-L: ~2 h per epoch at 448 px |
| Tiles or non-square input | At 448 px most photos (640 px wide) are already near full resolution |
| MegaDetector at 1280 px | Would mean re-running detection and every crop feature. Lower priority than improving the classifier |
| Reading the timestamp bar (OCR) | The photo already shows day vs night. The bar also carries camera-specific text, a shortcut that fails on new sites |
| DINOv3, SpeciesNet, Zamba, BioCLIP | Licence or training-data concerns (`docs/MODEL_SOURCES.md`) |

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Offline comparisons are noisy (28 sites) | A 2-number blend, the site bootstrap, gains of at least 0.02, and the public leaderboard as tie-breaker |
| The 448 px run runs out of memory with EMA | I run a 20-step memory check first. Fallback: EMA off (measured 3.2 GB) |
| The 448 px run overfits | EMA, a 6-epoch cosine schedule, patience 2, and the F1 gate |
| A long run is interrupted (sleep, Windows Update) | Keep the laptop plugged in, turn off sleep and pause updates. A crashed run restarts from the beginning |
| The 100%-data model can't be checked offline | One submission decides; the fold-0 version stays available |
| MegaDetector's training data is unclear | Caveat unchanged. MegaDetector-free fallback: the 0.9248 submission, and `box_safe_crop: false` |
| Box-safe cropping isn't tested on its own | It only removes label noise. If F1 fails its gate, a 224 px run isolates the cause |

---

## 14. Implementation notes

What was built, and where it differs from the text above:

1. **`blend` command.** `python main.py blend --name <name> --sources ... [--vs <source>]` writes `outputs/blend/<name>/`: `metrics.json`, `oof_predictions.csv`, `test_predictions.csv` and `submission.csv`. `--vs` takes a source (`blend:e0`, `stack:ft_l14_stack`), not a bare name. Without `--vs`, the reference is the best single source.
2. **Stacks save their predictions.** Every `stack` run now also writes `oof_predictions.csv` and `test_predictions.csv`, so any stack can be level 1 (`stack:<name>`). A stack made before this change has to be re-run once (about 1 minute).
3. **100%-data mode** is `train --model vit --run <run> --full` (not `--fold all`), followed by `predict --model vit --run <run> --full`, which writes `submission_full.csv`. Its blend source is `run:vit/<run>@full`. The run stops after the fold-0 best epoch but keeps the fold-0 learning-rate schedule.
4. **Box-safe zoom** gives blank photos no box, because a box on a blank photo is a false alarm. Animal photos without a confident box (below 0.2) get 80–100% zooms only.
5. `--epochs` and `--batch-size` now also apply to the `vit` section. Before, they were silently ignored for it.
6. The blend report shows the bootstrap win rate with one decimal (79.6%, not "80%").

Measured during implementation, without any training run:

- **Memory:** a 1-epoch smoke run of `f_dinov2_l14_448` (320 images) peaked at **4.11 GB** with EMA on, which fits the 6 GB card.
- **Box-safe crops:** a visual check on real photos showed that the animal box stays in view in every random zoom, from a 0.1%-area bird to a 21%-area civet.
- **E0** on the 3,183 fold-0 images (28 sites):

  | Model or ensemble | Fold-0 log loss |
  |---|---|
  | Level-1 stack `full_crops_det` | 0.7538 |
  | DINOv2-L fine-tuned at 224 px | 0.8635 |
  | Flat stack `ft_l14_stack` (the 0.7136 submission) | 0.7917 |
  | **E0 blend** (weights 0.62 / 0.38, T = 0.858) | **0.7464** |

  E0 beats the flat stack by 0.045 and wins in 79.6% of site resamples, just under the 80% bar. Against the level-1 stack alone, the gain is 0.007 (59% wins).

- **Tests:** 74 passed, 20 of them new in `tests/test_plan3.py`.
