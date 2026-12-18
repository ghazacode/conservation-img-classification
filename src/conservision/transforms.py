"""Image preprocessing and augmentation (step 1 of the pipeline)."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torchvision.transforms import v2

from .config import AugmentConfig

# A few camera-trap JPEGs can be truncated; load what is there instead of crashing mid-epoch.
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImagePreprocessor:
    """Steps applied to EVERY image (train, val and test) before any augmentation.

    1. Convert to RGB: night IR frames are greyscale, so all inputs get 3 channels.
    2. Crop the bottom info bar (brand logo + timestamp). It identifies the camera
       model and so the site; leaving it in invites shortcut learning that fails on
       the unseen test sites.
    """

    def __init__(self, crop_bottom_ratio: float):
        self.crop_bottom_ratio = crop_bottom_ratio

    def crop_bottom(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        cut = int(round(h * self.crop_bottom_ratio))
        return img.crop((0, 0, w, h - cut)) if cut > 0 else img

    def load(self, path: str | Path) -> Image.Image:
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.crop_bottom(img)


class ImageTransformFactory:
    """Builds the torchvision pipelines for training and evaluation.

    All outputs are square `img_size` tensors. Frames are mostly 16:9, and we
    squash rather than centre-crop so that an animal at the edge of the frame is
    never cut away.
    """

    def __init__(
        self,
        aug: AugmentConfig,
        img_size: int,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ):
        self.aug = aug
        self.img_size = img_size
        # Each backbone expects the colour statistics it was pretrained with
        # (ImageNet statistics for DINOv2; other model families differ).
        self.mean = tuple(mean)
        self.std = tuple(std)

    def _to_tensor(self) -> list:
        return [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),  # uint8 [0,255] -> float [0,1]
            v2.Normalize(self.mean, self.std),  # match the backbone's pretraining stats
        ]

    def build_train(self, crop: bool = True) -> v2.Compose:
        """crop=False leaves out the random zoom: the dataset then applies a
        BoxSafeResizedCrop itself, because that zoom needs each image's detector box."""
        a = self.aug
        s = self.img_size
        zoom = [v2.RandomResizedCrop((s, s), scale=(a.rrc_scale_min, 1.0), ratio=tuple(a.rrc_ratio), antialias=True)]
        return v2.Compose(
            [
                # Zoom in/out and vary framing: animals appear close-up, far away or half out of shot.
                *(zoom if crop else []),
                # Animals walk both ways. No vertical flip: upside-down animals never occur.
                v2.RandomHorizontalFlip(p=a.hflip_p),
                # Small tilt/shift: cameras are strapped to trees at slightly different angles.
                v2.RandomApply(
                    [v2.RandomAffine(degrees=a.affine_degrees, translate=(a.affine_translate, a.affine_translate))],
                    p=a.affine_p,
                ),
                # Lighting and sensor differences: sun vs shade, dawn/dusk, different camera models.
                v2.RandomApply(
                    [v2.ColorJitter(brightness=a.brightness, contrast=a.contrast, saturation=a.saturation, hue=a.hue)],
                    p=a.color_jitter_p,
                ),
                # Simulate night IR frames so species seen mostly by day are still recognised at night.
                v2.RandomGrayscale(p=a.grayscale_p),
                # Motion blur / out-of-focus animals moving past the lens.
                v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=a.blur_p),
                # Washed-out IR flash and very dark frames.
                v2.RandomAutocontrast(p=a.autocontrast_p),
                v2.RandomEqualize(p=a.equalize_p),
                *self._to_tensor(),
                # Occlusion by leaves and branches: forces the model to use the whole animal.
                v2.RandomErasing(p=a.erasing_p, scale=(0.02, 0.15)),
            ]
        )

    def build_eval(self) -> v2.Compose:
        # Deterministic: the same squash-resize as training, no randomness.
        return v2.Compose([v2.Resize((self.img_size, self.img_size), antialias=True), *self._to_tensor()])

    def build_box_safe_crop(self, nobox_min_scale: float) -> "BoxSafeResizedCrop":
        a = self.aug
        return BoxSafeResizedCrop(self.img_size, (a.rrc_scale_min, 1.0), tuple(a.rrc_ratio), nobox_min_scale)


class BoxSafeResizedCrop:
    """RandomResizedCrop that never zooms a detected animal out of the picture.

    A rodent covers ~2% of the frame. A plain random zoom into 40-100% of the frame
    sometimes cuts it out completely, and the model is then taught that an empty
    picture is a "rodent": exactly the blank-vs-animal confusion that costs the most.

    - Animal photo with a MegaDetector box: the usual random window size, but the
      window is placed so it contains the whole box (or at least its centre).
    - Animal photo without a box: only gentle zooms (`nobox_min_scale` .. 100% of the
      frame), because we do not know where the animal is.
    - Blank photo (box=None, is_animal=False): the ordinary random zoom.

    Called as `crop(img, box, is_animal)` by CameraTrapDataset; `box` is the
    normalised (xc, yc, w, h) of the preprocessed image (info bar already removed).
    """

    def __init__(
        self, size: int, scale: tuple[float, float], ratio: tuple[float, float],
        nobox_min_scale: float, rng: random.Random | None = None,
    ):
        self.size = size
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)
        self.nobox_min_scale = nobox_min_scale
        # Default: torch's RNG, which the DataLoader seeds differently in every worker.
        # A shared random.Random would give every worker the same "random" crops.
        self.rng = rng

    def _uniform(self, a: float, b: float) -> float:
        return self.rng.uniform(a, b) if self.rng is not None else a + (b - a) * torch.rand(1).item()

    def _randint(self, lo: int, hi: int) -> int:  # inclusive
        return self.rng.randint(lo, hi) if self.rng is not None else int(torch.randint(lo, hi + 1, (1,)).item())

    def _window(self, W: int, H: int, scale: tuple[float, float]) -> tuple[int, int]:
        """Window width/height, sampled exactly like torchvision's RandomResizedCrop."""
        log_r = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        for _ in range(10):
            target = W * H * self._uniform(*scale)
            aspect = math.exp(self._uniform(*log_r))
            w, h = int(round(math.sqrt(target * aspect))), int(round(math.sqrt(target / aspect)))
            if 0 < w <= W and 0 < h <= H:
                return w, h
        # Fallback, as torchvision: the largest window whose aspect ratio is allowed.
        if W / H < min(self.ratio):
            return W, int(round(W / min(self.ratio)))
        if W / H > max(self.ratio):
            return int(round(H * max(self.ratio))), H
        return W, H

    def _start(self, length: int, window: int, b0: float | None = None, b1: float | None = None) -> int:
        """Window start on one axis; with a box [b0, b1], the window keeps it in view."""
        lo, hi = 0.0, float(length - window)
        if b0 is not None:
            b0, b1 = max(0.0, b0), min(float(length), b1)
            if b1 - b0 <= window:  # the whole box fits: keep it whole
                lo, hi = max(lo, b1 - window), min(hi, b0)
            else:  # bigger than the window: keep at least its centre
                mid = (b0 + b1) / 2
                lo, hi = max(lo, mid - window), min(hi, mid)
        lo_i, hi_i = math.ceil(lo), math.floor(hi)
        if lo_i > hi_i:  # the allowed range is narrower than one pixel
            return min(max(int(round((lo + hi) / 2)), 0), length - window)
        return self._randint(lo_i, hi_i)

    def get_params(self, W: int, H: int, box: tuple | None, is_animal: bool) -> tuple[int, int, int, int]:
        """(left, top, width, height) of the crop window in pixels."""
        scale = self.scale
        if box is None and is_animal:
            scale = (max(self.scale[0], self.nobox_min_scale), self.scale[1])
        w, h = self._window(W, H, scale)
        if box is None:
            return self._start(W, w), self._start(H, h), w, h
        xc, yc, bw, bh = box
        left = self._start(W, w, (xc - bw / 2) * W, (xc + bw / 2) * W)
        top = self._start(H, h, (yc - bh / 2) * H, (yc + bh / 2) * H)
        return left, top, w, h

    def __call__(self, img: Image.Image, box: tuple | None, is_animal: bool) -> Image.Image:
        left, top, w, h = self.get_params(img.width, img.height, box, is_animal)
        # Squash to a square, as everywhere else in the pipeline (PIL bilinear is antialiased).
        return img.crop((left, top, left + w, top + h)).resize((self.size, self.size), Image.BILINEAR)


def denormalise(t: torch.Tensor) -> np.ndarray:
    """CHW normalised tensor -> HWC uint8-range float array, for plotting."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def save_augmentation_preview(
    paths: list[str],
    labels: list[str],
    preprocessor: ImagePreprocessor,
    factory: ImageTransformFactory,
    out_path: Path,
    n_aug: int = 4,
) -> Path:
    """Grid: each row = one image; first column = eval view, then `n_aug` random training views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_tf, eval_tf = factory.build_train(), factory.build_eval()
    rows, cols = len(paths), n_aug + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.4 * rows))
    axes = np.atleast_2d(axes)
    for r, (path, label) in enumerate(zip(paths, labels)):
        img = preprocessor.load(path)
        views = [eval_tf(img)] + [train_tf(img) for _ in range(n_aug)]
        for c, view in enumerate(views):
            ax = axes[r, c]
            ax.imshow(denormalise(view))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            if r == 0:
                ax.set_title("original (eval)" if c == 0 else f"augmented #{c}", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
