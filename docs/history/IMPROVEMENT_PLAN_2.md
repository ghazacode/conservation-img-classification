# Improvement Plan 2: Stronger Features and Animal-Detector Crops

Status: **approved and implemented (code, tests, smoke run). Full runs are started by you, see section 12.**
Scope: ConvNeXt / new backbones only. **YOLO is dropped.**
Training budget: **one training run per model (fold 0)**, no 5-fold training.

---

## 1. Where we are

| | Log loss | Accuracy |
|---|---|---|
| Our validation, fold 0 (held-out sites), `convnext/c1_ema` | 1.097 | 62.6% |
| **Public leaderboard** (same model) | **1.061** (rank #73) | – |
| Leaderboard #10 | 0.595 | – |
| Leaderboard #1 | 0.500 | – |

**What this tells us**

1. **The validation is trustworthy.** Fold 0 (1.097) and the public score (1.061) are close, so a gain measured on fold 0 should carry over to the leaderboard. We can test ideas locally and keep the 3 daily submissions for real milestones.
2. **Training tweaks won't close the gap.** The first improvement plan (EMA, LR schedule, Mixup and so on) is worth maybe 0.05–0.15. The top 10 is about 0.45 better than us, so the gap is in **what the model can see and knows**, not in how it is trained:
   - **Features:** ConvNeXt-Tiny with ImageNet weights doesn't transfer well to new camera sites (dark IR frames, blur, partial animals).
   - **Small animals:** rodents and birds cover a few dozen pixels of a full frame.
   - **Blank vs animal:** "blank" is our most confused class (precision 0.41).

---

## 2. Strategy in one picture

```
           ┌────────────────────────────────────────────────────────────┐
 Phase A   │ Frozen-feature check: which pretrained backbone "sees" best? │  ~1.5 h, cheap
           └───────────────┬────────────────────────────────────────────┘
                           │ best 1-2 backbones
           ┌───────────────▼────────────────────────────────────────────┐
 Phase B   │ Fine-tune the winner on full frames (one run, fold 0)       │  ~2-4 h
           └───────────────┬────────────────────────────────────────────┘
                           │
           ┌───────────────▼────────────────────────────────────────────┐
 Phase C   │ MegaDetector: find the animal, classify a close-up crop,    │  ~1-3 h
           │ use "no animal found" as evidence for blank                 │
           └───────────────┬────────────────────────────────────────────┘
                           │ full-frame probs + crop probs + detector signals
           ┌───────────────▼────────────────────────────────────────────┐
 Phase D   │ Stacker (small logistic regression) → calibrated submission │  minutes
           └────────────────────────────────────────────────────────────┘
```

Every phase ends at a **decision gate** (section 8). We continue only if the gain is real.

---

## 3. Competition-rule compliance (applies to every phase)

The rules allow pretrained models that are **public, free and open, and trained without any challenge data**. Before a model is used, its model card or paper is checked and the result is recorded in `docs/MODEL_SOURCES.md` (name, license, link, training data).

| Model family | Training data (per its documentation) | Status |
|---|---|---|
| DINOv2 (Meta) | LVD-142M, curated web images | ✅ allowed (Apache-2.0) |
| CLIP ViT (LAION-2B / DFN-2B) | web image-text pairs | ✅ allowed (open weights) |
| EVA-02 | ImageNet-22k (MIM) | ✅ allowed (MIT) |
| ConvNeXt CLIP (LAION) | web image-text pairs | ✅ allowed |
| BioCLIP (imageomics, v1) | TreeOfLife-10M (iNat21, BIOSCAN-1M, EOL) | ⚠️ verify the dataset card first |
| MegaDetector (v5 / v6) | many camera-trap datasets | ⚠️ verify that Taï National Park / PanAf data is not in its training list |
| DINOv3 | LVD-1689M | ⚠️ gated licence on Hugging Face; optional only |
| Zamba, SpeciesNet | may include Taï / PanAf camera-trap data | ❌ **not used** |

If MegaDetector can't be cleared, Phase C is replaced by section 6.5 (a fallback that needs no detector).

---

## 4. Phase A: frozen-feature check

**Question:** which pretrained backbone gives the best log loss on unseen sites with **no fine-tuning at all**?
**Why first:** it's cheap. Each image is passed through each backbone once and the result is stored, so trying a backbone costs minutes, not hours.

### 4.1 Method

1. **Same preprocessing as now:** bottom 10% info-bar crop, squash to a square.
2. **Run each backbone once** over all 20,952 images (train + test), and also on the horizontally flipped image, in fp16 on the RTX 3060.
3. **Pool the features:** CLS token + mean of patch tokens (concatenated) for ViTs, global average pool for CNNs.
4. **Store** them in `outputs/features/<backbone>/{train,test}.npy` (≤ 200 MB per backbone), with `ids.csv` for the row order.
5. **Fit a linear probe:** `StandardScaler` → multinomial `LogisticRegression`. Regularisation `C` is chosen by **site-grouped** 3-fold CV inside fold 0's training part, so no validation sites leak into the choice.
6. **Score and calibrate:** on fold 0's held-out sites, plus temperature scaling, exactly like our current models.
7. **Bonus, because probes are cheap:** fit the probe on **all 5 folds** in seconds and get out-of-fold predictions for all 16,488 training images. That gives a more reliable score and a stacking input (Phase D) without any 5-fold GPU training.

### 4.2 Candidates (all in timm, so no new heavy dependency)

| # | Backbone (timm name) | Params | Input | Why |
|---|---|---|---|---|
| A0 | `convnext_tiny.fb_in22k_ft_in1k` | 28M | 384 | **control**: our current backbone, frozen |
| A1 | `vit_base_patch14_reg4_dinov2.lvd142m` | 86M | 224 and 448 | self-supervised, very strong general features |
| A2 | `vit_large_patch14_reg4_dinov2.lvd142m` | 304M | 224 | bigger DINOv2; inference fits easily in 6 GB |
| A3 | `vit_large_patch14_clip_224.dfn2b` | 304M | 224 | CLIP features hold up well on hard, varied photos |
| A4 | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 87M | 448 | strong at high resolution, can be fine-tuned on 6 GB |
| A5 | `convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384` | 89M | 384 | strongest CNN option that can be fully fine-tuned on 6 GB |
| A6 | BioCLIP ViT-B/16 (needs `open_clip_torch`) | 86M | 224 | biology-specific; **only if cleared** in section 3 |

**Cost:** about 5–15 min of extraction per backbone. All candidates take **about 1–1.5 h** in total, unattended.

### 4.3 Output

A table `outputs/probe_results.csv` (backbone, input size, fold-0 log loss raw/calibrated, accuracy, 5-fold OOF log loss, extraction minutes) and a per-class recall comparison against the current model.

---

## 5. Phase B: fine-tune the winning backbone (one run, fold 0)

**Question:** how much better does the best backbone get when it's fine-tuned on our images?

### 5.1 Training recipe

The proven pieces of the current trainer are reused: AMP, EMA, warmup + cosine LR, early stopping on validation log loss, flip TTA and temperature scaling. New pieces:

| Change | Detail | Why |
|---|---|---|
| **LP-FT** (linear probe, then fine-tune) | Start the classifier head from the Phase A probe weights instead of random | Avoids the random head distorting good pretrained features in the first epochs; known to improve results on unseen domains (Kumar et al., 2022) |
| **Layer-wise LR decay for ViTs** | Extend `stage_depth()` to ViT blocks (`patch_embed`/`pos_embed` → 0, `blocks.i` → i+1), decay ≈ 0.75 | Standard for fine-tuning ViTs; keeps early layers nearly frozen |
| **Partial freezing** (ViT-L only) | Freeze the first 2/3 of blocks, train the last 8 + head | A full ViT-L fine-tune needs about 5 GB just for weights and optimiser state, too much for 6 GB |
| **Gradient checkpointing + small batches** | Batch 8–16 × gradient accumulation to an effective batch of 32 | Fits in 6 GB |
| **Lower LR, short schedule** | e.g. `lr 3e-5` for the body, 6–10 epochs | Strong backbones need gentle fine-tuning |

### 5.2 Size options on the 6 GB GPU

| Winner from Phase A | Fine-tune plan | Est. time / epoch | Est. total |
|---|---|---|---|
| ViT-B (DINOv2 / EVA-02) | full fine-tune at 224–448 with checkpointing | ~2–7 min | ~1–1.5 h |
| ConvNeXt-Base CLIP | full fine-tune at 384, batch 8 × 4 | ~7–9 min | ~1.5 h |
| ViT-L (DINOv2 / CLIP) | last 8 blocks + head at 224 | ~6–9 min | ~1.5–2 h |

If the probe alone is already close to the fine-tuned result (common with very strong features), Phase B can be skipped and the probe used directly.

### 5.3 Code

- The generic `TimmClassifier` gets ViT support (`img_size`, `freeze_blocks`, `head_init`), registered as a new model key `vit`, with its own config section.
- The existing ConvNeXt runs stay loadable.

---

## 6. Phase C: MegaDetector crops

**Question:** can we classify the animal better if we first find it, and can "no animal found" sharpen the blank class?

### 6.1 Run the detector once

- **Model:** MegaDetector v6 (Ultralytics-based weights load with the Ultralytics we already have) or v5a as fallback. Weights go in `weights/`.
- **Input:** each full image, with the info-bar crop applied to its output boxes.
- **Output:** `outputs/detections/detections.csv`, one row per box (`id, category, confidence, x, y, w, h`, normalised), plus per-image summaries: `max_animal_conf`, `n_animals`, `box_area`.
- **Cost:** about 20–40 min for 20,952 images on the 3060, unattended.

### 6.2 Check the signal before building on it

These diagnostics run on the training labels:

- **Blank vs animal:** ROC-AUC of `max_animal_conf` for "blank vs animal". If it's high (e.g. > 0.95), the detector is a strong blank signal.
- **Missed small animals:** detection rate per class at confidence 0.1 / 0.2 / 0.5, to see how many rodents and birds it misses.

### 6.3 Crop classifier

- **Crop:** the most confident animal box (confidence ≥ threshold, tuned), **expanded by 20% for context**, padded to a square, resized to the Phase A/B backbone's input size.
- **No box found:** the crop is the full frame, so every image gets a crop prediction.
- **Classify:**
  - *Option 1 (fast):* frozen features of the crops plus a linear probe, which reuses Phase A code.
  - *Option 2:* fine-tune the Phase B model on crops for a few epochs (one run).
- **Images with several animals:** the label applies to the image (one species per image), so classifying the top box is enough. Averaging the top-2 boxes is a cheap variant to test.

### 6.4 Why this should help

| Problem now | Effect of crops |
|---|---|
| Rodent / bird = a few dozen pixels | The crop is mostly animal, at full model resolution |
| Model learns site backgrounds | A crop contains little background |
| Blank confused with animals | The detector confidence is a direct "is there an animal?" signal |

### 6.5 Fallback if MegaDetector can't be used

- **Tiled view:** classify the full frame plus a 2×2 grid of overlapping tiles with the same backbone, and keep the maximum "animal" evidence across tiles.
- This keeps the small-animal benefit without the detector. It doesn't give the blank signal.

---

## 7. Phase D: stack everything, then calibrate

The signals are combined with a **small stacker** instead of a hand-picked weight.

- **Inputs per image (~20 numbers):**
  - full-frame log-probs (8)
  - crop log-probs (8)
  - `max_animal_conf`, `n_animals`, `box_area`, `no_box` flag
- **Model:** multinomial logistic regression with strong L2 regularisation. It's simple and hard to overfit.
- **Training rows:**
  - Probe models give 5-fold out-of-fold predictions on all 16,488 images (cheap).
  - A fine-tuned model has predictions only on fold 0's 3,183 validation images. There, the stacker is trained and scored with **site-grouped inner CV**, so it's never scored on the sites it was fitted on.
- **Final calibration:** temperature scaling on the stacker output.
- **Submission:** `outputs/stack/submission.csv`, validated by the existing `SubmissionWriter`.

**Optional final step (one extra run):** retrain the Phase B model on **100%** of the training data for the best epoch count found on fold 0, and reuse fold 0's temperature and stacker. It costs one run, uses about 25% more data, and has no validation of its own, which is standard practice.

---

## 8. Decision gates and targets

Expected values are **estimates, not promises**. The gates decide whether to continue.

| Gate | Condition (fold-0 calibrated log loss) | If met | If not met |
|---|---|---|---|
| **A** | best probe ≤ **1.00** (beats our fine-tuned 1.097) | Fine-tune that backbone in Phase B | Fine-tune ConvNeXt-Base CLIP anyway, with lower expectations |
| **B** | fine-tuned ≤ **0.85** | Submit (milestone 1), go to C | Keep the better of probe / fine-tune and still try C (crops help even weaker models) |
| **C** | crops + detector improve by ≥ **0.03** | Keep them in the stack | Drop crops, keep only the detector features if they help |
| **D** | stack beats the best single model by ≥ **0.02** | Submit the stack | Submit the best single model |

**Rough expectations (my estimate):**

| Stage | Log loss |
|---|---|
| Best frozen probe | ~0.85–1.05 |
| Fine-tuned strong backbone | ~0.70–0.90 |
| + detector crops and stacking | ~0.55–0.75 |
| Top-10 territory | ≤ 0.60 |

Reaching it is possible but not guaranteed.

**Noise rule (unchanged):** a gain below 0.02 on fold 0 doesn't count. Fold-0 validation has about 30 sites.

---

## 9. Code plan (OOP, same style as now)

| New / changed | Class / function | Responsibility |
|---|---|---|
| `features/extractor.py` (new) | `BackboneSpec`, `FeatureExtractor` | Load a timm / open_clip backbone, eval transform at its resolution, flip TTA, CLS + mean pooling |
| `features/store.py` (new) | `FeatureStore` | Save/load `train.npy`, `test.npy`, `ids.csv` per backbone; skip work already done |
| `probe.py` (new) | `LinearProbe` | Scaler + logistic regression, site-grouped C search, fold-0 and 5-fold OOF fits, predict test |
| `trainer.py` (changed) | `stage_depth()` | Add ViT block mapping for layer-wise LR decay |
| `models/timm_classifier.py` (changed) | `TimmClassifier` | ViT options: `img_size`, `freeze_blocks`, `head_init` (LP-FT) |
| `detection.py` (new) | `MegaDetectorRunner`, `DetectionSummary` | Batched detection, CSV output, per-image summary features, diagnostics |
| `crops.py` (new) | `CropMaker` | Box → expanded square crop (cached in `data/crops/`), full-frame fallback |
| `stacking.py` (new) | `StackingEnsembler` | Build meta-features, site-grouped inner CV, fit / predict / calibrate |
| `pipeline.py`, `main.py` (changed) | new commands | see below |

**New commands**

```bat
python main.py extract-features --backbone dinov2_b14 --device 0
python main.py probe            --backbone dinov2_b14            :: fold 0 + 5-fold OOF, seconds
python main.py probe-report                                      :: table of all probes
python main.py train            --model vit --fold 0 --exp configs\experiments\b1_dinov2.yaml
python main.py detect           --device 0                       :: MegaDetector, once
python main.py detect-report                                     :: blank AUC, per-class hit rate
python main.py extract-features --backbone dinov2_b14 --crops --device 0
python main.py stack            --fold 0                         :: fit + score the stacker
python main.py predict          --model stack --device 0
```

**Tests:**
- pooling output shapes
- the probe recovers a separable synthetic problem
- crop box maths (expansion, clipping, info-bar)
- the stacker's inner CV never shares sites between fit and score
- ViT layer-wise LR mapping
- the feature-store row order matches `ids.csv`

**New dependencies:**
- none for A0–A5 and Phase B (timm already installed)
- `open_clip_torch`, only for BioCLIP
- MegaDetector weights (and `PytorchWildlife` only if the v6 weights don't load with plain Ultralytics)

---

## 10. Order of work and time

| Step | What | My work | GPU time (unattended) |
|---|---|---|---|
| 1 | Compliance check of the models, write `MODEL_SOURCES.md` | short | – |
| 2 | Phase A code + tests | ~1 session | – |
| 3 | Phase A run: 5–6 backbones | – | ~1–1.5 h |
| 4 | **Gate A** review with you | – | – |
| 5 | Phase B code + one fine-tune run | short | ~1–2 h |
| 6 | **Gate B**, submission 1 | – | ~5 min predict |
| 7 | Phase C code, detection run, diagnostics | ~1 session | ~0.5–1 h |
| 8 | Crop features / crop fine-tune | – | ~0.3–1.5 h |
| 9 | Phase D stacker, **gates C + D**, submission 2 | short | minutes |
| 10 | Optional: retrain on 100% data, submission 3 | – | ~1–2 h |
| 11 | Update README (results, method, sources) | short | – |

**Total GPU time:** about 5–9 hours, split into separate runs of at most about 2 hours each. Each run can be started from Command Prompt.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A strong backbone doesn't fit in 6 GB for fine-tuning | Partial freezing, checkpointing, batch 8; or use the probe directly |
| MegaDetector not cleared, or it misses tiny animals | Section 6.5 tiled fallback; crops never replace the full frame, they are added next to it |
| Stacker overfits fold 0 (~30 sites) | Few inputs, strong L2, site-grouped inner CV, gate D threshold |
| Hugging Face download limits | Weights are cached in `weights/` after the first download |
| 16.6 GB system RAM | Features are float16 on disk, ≤ 200 MB per backbone; images streamed, never all in memory |
| Leaderboard overfitting | Decisions are made on validation; at most one submission per milestone |

---

## 12. Implementation notes

**Deviations from the plan text:**
- The probe uses a GPU softmax regression (`softmax_regression.py`) instead of scikit-learn's `LogisticRegression`. It's the same model, fitted in seconds, so the L2 search and all 5 folds stay cheap.
- `stack` writes the submission itself (`outputs/stack/<name>/submission.csv`), so there is no separate `predict --model stack`.
- Tiling fallback (section 6.5) and the optional retrain on 100% of the data (section 7) are **not implemented**. Both are decided after Phase C results.
- A probe is a complete model, so every probe also writes `outputs/probe/<key>/submission.csv`.
- MegaDetector: `MDV6-yolov9-c.pt` loads with the installed Ultralytics, so `PytorchWildlife` is not needed. Its training-data status is still ⚠️, see `docs/MODEL_SOURCES.md`.

**Files:**
- New: `features/extractor.py`, `features/store.py`, `softmax_regression.py`, `probe.py`, `detection.py`, `crops.py`, `stacking.py`.
- Phase B experiment files: `configs/experiments/b_*.yaml` and `bc_dinov2_b14_crops.yaml`.
- Tests: `tests/test_plan2.py`.
