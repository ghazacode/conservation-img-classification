"""FeatureExtractor: run a frozen pretrained backbone once over every image."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import AugmentConfig, BackboneSpec
from ..dataset import CameraTrapDataset
from ..transforms import ImageTransformFactory
from ..utils import get_logger


def create_backbone(timm_name: str, img_size: int, pretrained: bool = True, **kwargs) -> torch.nn.Module:
    """timm model, asking for `img_size` where the architecture supports it.

    ViTs (e.g. DINOv2) accept img_size and resample their position embeddings;
    CNNs do not take the argument and work at any size anyway.
    """
    import timm

    try:
        return timm.create_model(timm_name, pretrained=pretrained, img_size=img_size, **kwargs)
    except TypeError:
        return timm.create_model(timm_name, pretrained=pretrained, **kwargs)


class FeatureExtractor:
    """Pretrained backbone -> one embedding per image.

    Embedding = the model's own pooled vector (what its classifier head would see)
    plus, for ViTs, the mean of the patch tokens. The CLS token summarises the
    scene; the patch mean keeps more of the local detail that small animals need.
    """

    def __init__(
        self, spec: BackboneSpec, aug: AugmentConfig, device: torch.device, num_workers: int = 4, tta: bool = True
    ):
        self.spec = spec
        self.device = device
        self.num_workers = num_workers
        self.tta = tta
        self.logger = get_logger()
        self.pooled_dim: int | None = None
        self.model, mean, std = self._build()
        self.transform = ImageTransformFactory(aug, spec.img_size, mean, std).build_eval()

    # ----------------------------------------------------------------- build
    def _build(self):
        import timm

        # num_classes=0 removes the ImageNet classifier: we only want the features.
        model = create_backbone(self.spec.timm_name, self.spec.img_size, pretrained=True, num_classes=0)
        cfg = timm.data.resolve_model_data_config(model)
        model = model.to(self.device).eval()
        if not hasattr(model, "blocks"):
            model = model.to(memory_format=torch.channels_last)  # faster for CNNs
        return model, tuple(cfg["mean"]), tuple(cfg["std"])

    # ----------------------------------------------------------------- embed
    @torch.inference_mode()
    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        f = self.model.forward_features(x)
        pooled = self.model.forward_head(f, pre_logits=True)
        self.pooled_dim = pooled.shape[1]
        if f.ndim == 3:  # ViT tokens (B, N, D): add the mean of the patch tokens
            n_prefix = getattr(self.model, "num_prefix_tokens", 1)
            pooled = torch.cat([pooled, f[:, n_prefix:].mean(1)], dim=1)
        return pooled.float()

    def extract(self, paths: list[str], loader_obj) -> np.ndarray:
        """Features for `paths`. `loader_obj.load(path)` returns the PIL image
        (ImagePreprocessor for full frames, CropMaker for detector crops)."""
        ds = CameraTrapDataset(paths, loader_obj, self.transform)
        loader = DataLoader(
            ds, batch_size=self.spec.batch_size, shuffle=False, num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda", persistent_workers=False,
        )
        use_amp = self.device.type == "cuda"
        out, t0, n_batches = [], time.time(), len(loader)
        for i, (x, _) in enumerate(loader, 1):
            x = x.to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                emb = self._embed(x)
                if self.tta:  # the mirrored view: an animal facing left or right is the same animal
                    emb = 0.5 * (emb + self._embed(torch.flip(x, dims=[3])))
            out.append(emb.cpu())
            if i % 50 == 0 or i == n_batches:
                rate = i * self.spec.batch_size / max(time.time() - t0, 1e-6)
                self.logger.info("  batch %d/%d | %.0f img/s", i, n_batches, rate)
        return torch.cat(out).numpy()
