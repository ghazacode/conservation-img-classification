# Development history

These are the plans written during development, in order. Each was agreed before its code was written, and each starts from the leaderboard and validation results of the one before. They record why the final model looks the way it does.

They describe the code **as it was then**. Some of what they mention has since been removed to keep the repository focused on the final model (blend h2). That includes the ConvNeXt and YOLO26 models, `scripts/run_experiments.py`, the `compare` / `prepare-yolo` / `phase-a` commands, the other backbones, and most experiment files. For how to run the current code, see the [main README](../../README.md).

| Plan | Written after | Main idea | Public log loss after it |
|---|---|---|---|
| [PLAN.md](PLAN.md) | the problem statement | site-grouped validation, info-bar crop, augmentation, ConvNeXt-T and YOLO26-cls | not submitted (fold 0: 1.124) |
| [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) | the first fold-0 run | small, separately scored ConvNeXt / YOLO26 experiments (EMA and others) | 1.0613 |
| [IMPROVEMENT_PLAN_2.md](IMPROVEMENT_PLAN_2.md) | ConvNeXt stopped improving | Phase A: frozen-backbone probes. Phase B: fine-tune DINOv2-L. Phase C: MegaDetector crops. Phase D: stacking | 0.9248 → 0.7316 → 0.7136 |
| [IMPROVEMENT_PLAN_3.md](IMPROVEMENT_PLAN_3.md) | the stack reached 0.7136 | Phase E: two-level ensemble. Phase F: fine-tune at 448 px and on crops. Phase H: retrain on 100% of the data | 0.5891 → 0.5756 → **0.5661** |
