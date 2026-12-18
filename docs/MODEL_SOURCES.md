# Pretrained models and the competition rules

**Competition rule** (problem description, "Dataset" section):

> External data not provided through the challenge is not allowed for use in this competition. However, participants can use pre-trained computer vision models as long as they are publicly available freely and openly without any use of challenge data.

This page lists every pretrained model this project uses, with its source, licence and training data, as stated in its public documentation. ✅ means the documentation shows no use of challenge data. ⚠️ means this could not be confirmed, so check it yourself before a leaderboard submission depends on it.

Last reviewed: 2026-12-18.

## Used by the final model (blend h2)

| Use | Model | Publisher | Licence | Pretraining data (per model card) | Status |
|---|---|---|---|---|---|
| Frozen features for the three probes (`dinov2_l14_448`, `dinov2_l14_448_crops`, `dinov2_l14_crops`) and the backbone of the fine-tuned models F1 and F2 | `vit_large_patch14_reg4_dinov2.lvd142m` (timm), from [DINOv2](https://github.com/facebookresearch/dinov2) | Meta AI | Apache-2.0 | LVD-142M: curated web images, self-supervised, no labels | ✅ |
| Animal boxes: crops, the five detector numbers in the stacker, and the box-safe zoom of F1 | MegaDetector v6, `MDV6-yolov9-c.pt` ([Zenodo record 15398270](https://zenodo.org/records/15398270)), from [Pytorch-Wildlife](https://github.com/microsoft/CameraTraps) | Microsoft AI for Good | see the Pytorch-Wildlife model zoo (the Ultralytics-based variants may be AGPL-3.0) | camera-trap images from many partner organisations | ⚠️ **not confirmed** that Taï National Park / PanAf photos are absent from its training data |

The weights download automatically on first use: DINOv2 from Hugging Face (about 1.2 GB), and MegaDetector from Zenodo into `weights/` (about 50 MB).

## What to do about MegaDetector ⚠️

- **Check it.** Read the training-data section of the MegaDetector documentation ([github.com/agentmorris/MegaDetector](https://github.com/agentmorris/MegaDetector), `megadetector.md`), or ask in the competition forum.
- **If it cannot be confirmed,** leave the detector out. The detector inputs (`det`, the `*_crops` probes, F2 and F1's box-safe zoom) are optional for exactly this reason. Use only these:
  - the full-frame probe `probe:dinov2_l14_448` (its own submission is `outputs/probe/dinov2_l14_448/submission.csv`);
  - a copy of F1 without the box-safe zoom: copy `configs/experiments/f_dinov2_l14_448.yaml` under a new name and set `box_safe_crop: false`;
  - blend them with the `blend` command.
- **Expect a worse score than h2.** The best probe without the detector has an out-of-fold log loss of 0.7586, against 0.7094 for the stack that uses it.

## Compared during development, not in the final model

The probe comparison (see the guide, section "Frozen features and linear probes") scored these backbones before the fine-tuning budget went to DINOv2-L. They are no longer in `configs/config.yaml`, so you can add one back under `features.backbones` to rerun the comparison.

| Model (timm / source) | Publisher | Licence | Pretraining data | Probe log loss, out-of-fold, full frames |
|---|---|---|---|---|
| `vit_large_patch14_reg4_dinov2.lvd142m` at 224 px | Meta AI | Apache-2.0 | LVD-142M | 0.9032 |
| `vit_base_patch14_reg4_dinov2.lvd142m` at 448 / 224 px | Meta AI | Apache-2.0 | LVD-142M | 0.9260 / 1.0726 |
| `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | BAAI | MIT | ImageNet-22k (masked image modelling + fine-tune), ImageNet-1k | 1.1310 |
| `convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384` | LAION / timm | Apache-2.0 / MIT | LAION-2B image–text pairs, then ImageNet-12k/1k | 1.1582 |
| `vit_large_patch14_clip_224.dfn2b` | Apple (DFN) | Apple sample-code licence (open weights) | DFN-2B filtered web image–text pairs | 1.2606 |
| `convnext_tiny.fb_in22k_ft_in1k` (also the first fine-tuned model) | Meta AI | Apache-2.0 | ImageNet-22k → ImageNet-1k | 1.3309 |
| Ultralytics YOLO26-cls (an early baseline, fine-tuned) | Ultralytics | AGPL-3.0 | ImageNet | not probed |

## Not used

| Model | Reason |
|---|---|
| Zamba (DrivenData) | Built for, and likely trained on, PanAf / Taï chimpanzee camera-trap videos: a risk of challenge-data use. |
| SpeciesNet (Google) | Trained on very large camera-trap collections that may include this data: a risk of challenge-data use. |
| DINOv3 (Meta AI) | Released under Meta's custom DINOv3 License, not an open-source licence. The official weights need an access request (timm's copies are not gated but carry the same licence). Not used, to keep the "freely and openly" rule simple to meet. |

Sources for this review: the timm / Hugging Face model card of each model, the Pytorch-Wildlife model zoo (microsoft.github.io/Pytorch-Wildlife/model_zoo), and the competition's problem description.
