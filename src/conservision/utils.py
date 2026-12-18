"""Small shared helpers: logging, seeding, CUDA device resolution."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch


def get_logger(name: str = "conservision") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    """Fix every random source so runs are repeatable (up to cuDNN nondeterminism)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | int, logger: logging.Logger | None = None) -> torch.device:
    """Return the CUDA device to train on and stop early if CUDA is missing.

    Fine-tuning a ViT-L on the CPU would take days, so we fail loudly instead of
    silently falling back. Pass "cpu" explicitly only for debugging.
    """
    logger = logger or get_logger()
    dev = str(device).lower()
    if dev == "cpu":
        logger.warning("Running on CPU on purpose: expect very slow training.")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available to PyTorch. Install the CUDA build, e.g.\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126\n"
            "or pass --device cpu to run (slowly) on the CPU."
        )

    index = int(dev.split(":")[-1]) if dev.replace("cuda:", "").isdigit() else 0
    props = torch.cuda.get_device_properties(index)
    logger.info("Using GPU %d: %s (%.1f GB VRAM)", index, props.name, props.total_memory / 1024**3)
    # Input size is fixed, so cuDNN can benchmark and cache the fastest conv kernels.
    torch.backends.cudnn.benchmark = True
    return torch.device(f"cuda:{index}")


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)  # subtract the row max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def clip_and_normalise(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Keep probabilities away from 0/1 so one confident mistake cannot blow up log loss."""
    probs = np.clip(probs, eps, 1.0 - eps)
    return probs / probs.sum(axis=1, keepdims=True)
