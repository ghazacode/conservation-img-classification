"""TimmClassifier: fine-tunes a timm backbone (DINOv2 ViT-L/14 in the final model).

CLI name `vit`, config section `vit:`, outputs in outputs/vit/<run>/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..dataset import CameraTrapDataset
from ..trainer import Trainer, count_layers, layer_depth, run_inference
from ..transforms import IMAGENET_MEAN, IMAGENET_STD, ImageTransformFactory
from .base import BaseClassifier

BLANK = "blank"  # the class name of empty photos (config.yaml `classes`)


class TimmClassifier(BaseClassifier):
    name = "vit"
    config_section = "vit"

    def __init__(self, cfg, device, run_dir, fold):
        super().__init__(cfg, device, run_dir, fold)
        self.mcfg = getattr(cfg, self.config_section)
        self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        self.factory = ImageTransformFactory(cfg.augment, self.mcfg.img_size)
        self.model: torch.nn.Module | None = None
        self._boxes: dict | None = None  # id -> detector box, loaded once for box-safe zoom
        if self.mcfg.use_crops:
            self.preprocessor = self._crop_loader()

    # ----------------------------------------------------------------- build
    def _crop_loader(self):
        """Crop model: every image is replaced by its MegaDetector close-up."""
        from ..crops import CropMaker
        from ..detection import DetectionSummary

        summary = DetectionSummary.load(self.cfg.output_dir / "detections")
        d = self.cfg.detection
        self.logger.info("Using MegaDetector crops (%d images have a box)", int(summary["has_box"].sum()))
        return CropMaker(self.preprocessor, summary, d.crop_expand, d.min_crop_px)

    def _create_model(self, backbone: str, pretrained: bool, img_size: int | None = None, **kwargs) -> torch.nn.Module:
        import timm

        from ..features import create_backbone

        # Replace the ImageNet head with an 8-class head; drop_path (stochastic depth)
        # regularises the backbone during fine-tuning. ViTs also receive img_size
        # (DINOv2 is pretrained at 518 px; its position embeddings are resampled).
        model = create_backbone(
            backbone, img_size or self.mcfg.img_size, pretrained=pretrained, num_classes=len(self.classes),
            drop_path_rate=self.mcfg.drop_path_rate, **kwargs,
        )
        if self.mcfg.grad_checkpointing:
            model.set_grad_checkpointing(True)  # recompute activations: less VRAM, ~20-30% slower
        # Each backbone has its own pretraining colour statistics.
        data_cfg = timm.data.resolve_model_data_config(model)
        self.mean, self.std = tuple(data_cfg["mean"]), tuple(data_cfg["std"])
        # channels_last memory layout runs faster on Tensor Cores with AMP.
        return model.to(self.device, memory_format=torch.channels_last)

    def _freeze(self, model: torch.nn.Module) -> None:
        """Freeze embeddings + the first `freeze_blocks` blocks.

        A full ViT-L fine-tune needs ~5 GB for weights + optimiser state alone;
        training only the top blocks fits in 6 GB and changes the generic early
        features least, which also helps on unseen sites.
        """
        k = self.mcfg.freeze_blocks
        if k <= 0:
            return
        n_layers = count_layers(model)
        frozen = 0
        for name, p in model.named_parameters():
            if layer_depth(name, n_layers) <= k:
                p.requires_grad_(False)
                frozen += p.numel()
        total = sum(p.numel() for p in model.parameters())
        self.logger.info("Froze embeddings + %d/%d blocks: %.0fM of %.0fM parameters", k, n_layers, frozen / 1e6, total / 1e6)

    def _init_head_from_probe(self, model: torch.nn.Module) -> None:
        """LP-FT: start the classifier from the linear probe instead of random.

        A random head sends large, noisy gradients into the pretrained body in the
        first epochs and distorts the very features that made the backbone good.
        """
        key = self.mcfg.head_init.split(":", 1)[1]
        path = self.cfg.output_dir / "probe" / key / "head_init.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the probe for '{key}' first (or clear head_init).")
        init = torch.load(path, map_location="cpu")
        if init["timm_name"] != self.mcfg.backbone:
            raise ValueError(f"head_init was fitted on {init['timm_name']}, but the backbone is {self.mcfg.backbone}.")
        if init["classes"] != self.classes:
            raise ValueError("head_init class order differs from config classes.")
        head = model.get_classifier()
        if tuple(head.weight.shape) != tuple(init["weight"].shape):
            raise ValueError(f"head_init shape {tuple(init['weight'].shape)} != head {tuple(head.weight.shape)}.")
        with torch.no_grad():
            head.weight.copy_(init["weight"])
            head.bias.copy_(init["bias"])
        self.logger.info("Classifier head initialised from probe '%s' (LP-FT)", key)

    def _detector_boxes(self) -> dict:
        """id -> normalised (xc, yc, w, h) of the best confident MegaDetector animal box."""
        if self._boxes is None:
            from ..detection import DetectionSummary

            summary = DetectionSummary.load(self.cfg.output_dir / "detections")
            boxed = summary[summary["has_box"] == 1]  # has_box = confidence >= detection.crop_conf (0.2)
            self._boxes = {r.id: (r.box_xc, r.box_yc, r.box_w, r.box_h) for r in boxed.itertuples(index=False)}
        return self._boxes

    def _loader(self, df: pd.DataFrame, train: bool) -> DataLoader:
        labels = df["label_idx"].tolist() if "label_idx" in df else None
        pre_crop, crop_info = None, None
        if train and self.mcfg.box_safe_crop:
            # The random zoom keeps each animal's detector box in view. Blank photos get
            # no box (a box on a blank is a false alarm) and keep the ordinary zoom.
            boxes = self._detector_boxes()
            is_animal = (df["label"] != BLANK).tolist()
            crop_info = [(boxes.get(i) if animal else None, animal) for i, animal in zip(df["id"], is_animal)]
            pre_crop = self.factory.build_box_safe_crop(self.mcfg.box_safe_nobox_min_scale)
            transform = self.factory.build_train(crop=False)
            self.logger.info(
                "Box-safe zoom: %d of %d animal photos have a detector box (the rest get gentle zooms only)",
                sum(b is not None for b, _ in crop_info), sum(is_animal),
            )
        else:
            transform = self.factory.build_train() if train else self.factory.build_eval()
        ds = CameraTrapDataset(df["path"].tolist(), self.preprocessor, transform, labels, pre_crop, crop_info)

        nw = self.mcfg.num_workers
        return DataLoader(
            ds,
            batch_size=self.mcfg.batch_size if train else self.mcfg.predict_batch_size,
            shuffle=train,
            num_workers=nw,
            pin_memory=self.device.type == "cuda",  # faster host -> GPU copies
            persistent_workers=nw > 0,  # Windows spawns workers slowly; keep them alive between epochs
            drop_last=train,
        )

    # ------------------------------------------------------------- interface
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None, stop_after: int | None = None) -> list[dict]:
        """val_df=None: 100%-data mode, trains `stop_after` epochs with no validation."""
        if val_df is None:
            self.logger.info("Training %s on ALL %d images (no validation) for %s epochs",
                             self.mcfg.backbone, len(train_df), stop_after or self.mcfg.epochs)
        else:
            self.logger.info(
                "Training %s on %d images, validating on %d images from unseen sites",
                self.mcfg.backbone, len(train_df), len(val_df),
            )
        self.model = self._create_model(self.mcfg.backbone, self.mcfg.pretrained)
        self.factory = ImageTransformFactory(self.cfg.augment, self.mcfg.img_size, self.mean, self.std)
        if self.mcfg.head_init:
            self._init_head_from_probe(self.model)
        self._freeze(self.model)

        def save_checkpoint(row: dict, weights: torch.nn.Module) -> None:
            # `weights` is the EMA copy when EMA is on, otherwise the trained model.
            self.best_epoch = int(row["epoch"])
            torch.save(
                {
                    "state_dict": weights.state_dict(),
                    "backbone": self.mcfg.backbone,
                    "img_size": self.mcfg.img_size,
                    "mean": self.mean,
                    "std": self.std,
                    "use_crops": self.mcfg.use_crops,
                    "classes": self.classes,
                    "epoch": row["epoch"],
                    "val_log_loss": row["val_log_loss"],
                },
                self.checkpoint_path,
            )

        trainer = Trainer(self.model, self.mcfg, self.device, len(self.classes), on_improve=save_checkpoint)
        val_loader = None if val_df is None else self._loader(val_df, train=False)
        history = trainer.fit(self._loader(train_df, train=True), val_loader, stop_after=stop_after)
        pd.DataFrame(history).to_csv(self.run_dir / "history.csv", index=False)
        self.load()  # continue with the BEST epoch, not the last one
        return history

    def load(self) -> "TimmClassifier":
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        if ckpt["classes"] != self.classes:
            raise ValueError("Checkpoint class order differs from config classes.")
        # Rebuild with the checkpoint's own settings so older runs stay loadable.
        self.model = self._create_model(
            ckpt["backbone"], pretrained=False, img_size=ckpt["img_size"], **ckpt.get("model_kwargs", {})
        )
        self.model.load_state_dict(ckpt["state_dict"])
        mean, std = ckpt.get("mean", IMAGENET_MEAN), ckpt.get("std", IMAGENET_STD)
        self.factory = ImageTransformFactory(self.cfg.augment, ckpt["img_size"], mean, std)
        self.best_epoch = int(ckpt["epoch"])
        # A 100%-data model has no validation score (NaN): say so instead of printing "nan".
        score = ckpt["val_log_loss"]
        shown = "no validation: 100%-data run" if np.isnan(score) else f"val_log_loss {score:.4f}"
        self.logger.info("Loaded %s (epoch %d, %s)", self.checkpoint_path, ckpt["epoch"], shown)
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            self.load()
        logits, _ = run_inference(self.model, self._loader(df, train=False), self.device, tta=self.mcfg.tta)
        return logits
