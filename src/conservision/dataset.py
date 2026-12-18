"""PyTorch Dataset for camera-trap images."""

from __future__ import annotations

from typing import Callable, Sequence

from torch.utils.data import Dataset

from .transforms import ImagePreprocessor


class CameraTrapDataset(Dataset):
    """Yields (image_tensor, label_idx). Test images have no label and yield -1.

    Optional `pre_crop`: a crop that needs per-image information, called as
    `pre_crop(img, *crop_info[idx])` before `transform`, e.g. BoxSafeResizedCrop with
    (detector box or None, is_animal).
    """

    def __init__(
        self,
        paths: Sequence[str],
        preprocessor: ImagePreprocessor,
        transform: Callable,
        labels: Sequence[int] | None = None,
        pre_crop: Callable | None = None,
        crop_info: Sequence[tuple] | None = None,
    ):
        if labels is not None and len(labels) != len(paths):
            raise ValueError("paths and labels must have the same length.")
        if pre_crop is not None and (crop_info is None or len(crop_info) != len(paths)):
            raise ValueError("pre_crop needs one crop_info entry per image.")
        self.paths = list(paths)
        self.labels = None if labels is None else [int(x) for x in labels]
        self.preprocessor = preprocessor
        self.transform = transform
        self.pre_crop = pre_crop
        self.crop_info = None if crop_info is None else list(crop_info)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        # Preprocess (RGB + info-bar crop) first, then augmentation/normalisation.
        img = self.preprocessor.load(self.paths[idx])
        if self.pre_crop is not None:
            img = self.pre_crop(img, *self.crop_info[idx])
        x = self.transform(img)
        y = -1 if self.labels is None else self.labels[idx]
        return x, y
