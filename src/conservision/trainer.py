"""Trainer: the PyTorch fine-tuning loop (AMP, gradient accumulation, EMA, layer-wise LR decay)."""

from __future__ import annotations

import math
import re
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader

from .config import TimmConfig
from .utils import clip_and_normalise, get_logger, softmax


def run_inference(
    model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, labels) for a whole loader, on the GPU with fp16 autocast."""
    model.eval()
    use_amp = device.type == "cuda"
    all_logits, all_labels = [], []
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for x, y in loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            logits = model(x).float()
            if tta:
                # Test-time augmentation: average with the mirrored image. Cheap and
                # usually lowers log loss because the two views' errors partly cancel.
                logits = 0.5 * (logits + model(torch.flip(x, dims=[3])).float())
            all_logits.append(logits.cpu())
            all_labels.append(y)
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


# Parameters that sit before the first block/stage (patch embedding, tokens, stem).
_EMBED_PREFIXES = ("stem", "patch_embed", "cls_token", "reg_token", "pos_embed", "norm_pre", "mask_token")


def layer_depth(param_name: str, n_layers: int) -> int:
    """Depth of a parameter for layer-wise LR decay and partial freezing.

    0           = embeddings / stem
    i + 1       = ViT `blocks.i` (or CNN `stages.i`)
    n_layers + 1 = final norm and classifier head (and anything unrecognised)
    """
    if param_name.startswith(_EMBED_PREFIXES):
        return 0
    m = re.match(r"(?:stages|blocks)\.(\d+)\.", param_name)
    if m:
        return int(m.group(1)) + 1
    return n_layers + 1


def count_layers(model: nn.Module) -> int:
    """Number of blocks (ViT) or stages (CNN) used by `layer_depth`."""
    for attr in ("blocks", "stages"):
        layers = getattr(model, attr, None)
        if layers is not None:
            return len(layers)
    return 4


class Trainer:
    """AdamW + warmup/cosine LR + AMP + gradient accumulation + early stopping on val log loss."""

    def __init__(
        self,
        model: nn.Module,
        cfg: TimmConfig,
        device: torch.device,
        n_classes: int,
        on_improve: Callable[[dict, nn.Module], None],
        log_every: int = 100,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.n_classes = n_classes
        self.on_improve = on_improve
        self.log_every = log_every
        self.use_amp = device.type == "cuda"
        self.logger = get_logger()

        # Light label smoothing curbs over-confidence, which log loss punishes.
        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

        # Weight EMA: a slowly moving average of the weights. It is what we validate
        # and save; it smooths out the epoch-to-epoch noise of the raw weights.
        self.ema = None
        if cfg.ema_decay > 0:
            from timm.utils import ModelEmaV3

            # use_warmup ramps the decay up, so early epochs are not dominated by the
            # starting point.
            self.ema = ModelEmaV3(model, decay=cfg.ema_decay, use_warmup=True)

    @property
    def eval_model(self) -> nn.Module:
        """The weights that are validated and checkpointed (EMA if enabled)."""
        return self.ema.module if self.ema is not None else self.model

    # ------------------------------------------------------------- optimiser
    def _param_groups(self) -> list[dict]:
        """Per-group learning rates.

        - The new classifier head trains faster (head_lr_mult) than the pretrained body.
        - Layer-wise LR decay (layer_decay < 1): each earlier stage gets a smaller LR,
          lr * layer_decay ** (distance from the top). Early layers hold generic
          edges/textures that transfer well to unseen sites, so we change them least.
        - No weight decay on 1-D params (biases and norm scales).
        """
        head_ids = {id(p) for p in self.model.get_classifier().parameters()}
        n_layers = count_layers(self.model)
        top = n_layers + 1
        groups: dict[tuple[str, int, bool], list] = {}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue  # frozen layers (freeze_blocks) are not optimised at all
            part = "head" if id(p) in head_ids else "body"
            depth = top if part == "head" else layer_depth(name, n_layers)
            decay = p.ndim > 1
            groups.setdefault((part, depth, decay), []).append(p)

        out = []
        for (part, depth, decay), params in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
            scale = self.cfg.layer_decay ** (top - depth)
            if part == "head":
                scale *= self.cfg.head_lr_mult
            out.append({
                "params": params, "lr": self.cfg.lr * scale,
                "weight_decay": self.cfg.weight_decay if decay else 0.0,
                "name": f"{part}_d{depth}_{'decay' if decay else 'nodecay'}",
            })
        return out

    def _scheduler(self, optimizer, steps_per_epoch: int):
        total = max(1, self.cfg.epochs * steps_per_epoch)
        warmup = int(self.cfg.warmup_epochs * steps_per_epoch)

        def lr_factor(step: int) -> float:
            # Linear warmup protects the pretrained weights from large early updates,
            # then cosine decay lets the model settle into a good minimum.
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # ------------------------------------------------------------------ loop
    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None, stop_after: int | None = None) -> list[dict]:
        """Train; validate each epoch and checkpoint the best one.

        100%-data mode: `val_loader=None` trains every image with no
        validation and checkpoints the final weights once, after `stop_after` epochs.
        The LR schedule is still sized for `cfg.epochs`, so stopping after the fold-0
        run's best epoch reproduces that run's learning-rate path exactly.
        """
        accum = self.cfg.accum_steps
        steps_per_epoch = len(train_loader) // accum
        if steps_per_epoch == 0:
            raise ValueError("Not enough training batches for one optimiser step; lower accum_steps.")

        groups = self._param_groups()
        if self.cfg.layer_decay < 1.0:
            shown = [g for g in groups if g["weight_decay"] > 0]
            if len(shown) > 8:  # ViTs have 12-24 blocks: show the ends only
                shown = shown[:3] + shown[-3:]
            self.logger.info("Layer-wise LR: %s", ", ".join(f"{g['name']}={g['lr']:.2e}" for g in shown))
        optimizer = torch.optim.AdamW(groups)
        scheduler = self._scheduler(optimizer, steps_per_epoch)
        # GradScaler keeps fp16 gradients from underflowing to zero.
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        n_epochs = self.cfg.epochs if stop_after is None else min(stop_after, self.cfg.epochs)
        history, best, bad_epochs = [], float("inf"), 0
        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = self._train_one_epoch(train_loader, optimizer, scheduler, scaler, epoch, steps_per_epoch)

            val_ll, val_acc = float("nan"), float("nan")
            if val_loader is not None:
                # Model selection uses the COMPETITION metric on held-out sites, not accuracy.
                val_logits, val_labels = run_inference(self.eval_model, val_loader, self.device, tta=False)
                probs = clip_and_normalise(softmax(val_logits))
                val_ll = float(log_loss(val_labels, probs, labels=list(range(self.n_classes))))
                val_acc = float((probs.argmax(1) == val_labels).mean())

            row = {
                "epoch": epoch, "train_loss": train_loss, "val_log_loss": val_ll, "val_accuracy": val_acc,
                "lr": max(g["lr"] for g in optimizer.param_groups if not g["name"].startswith("head")),
                "seconds": round(time.time() - t0, 1),
            }
            if self.device.type == "cuda":
                row["max_vram_gb"] = round(torch.cuda.max_memory_allocated(self.device) / 1024**3, 2)
            history.append(row)
            scores = "no validation: 100%-data run" if val_loader is None else f"val_log_loss {val_ll:.4f} | val_acc {val_acc:.4f}"
            self.logger.info("epoch %d/%d | train_loss %.4f | %s | %.0fs", epoch, n_epochs, train_loss, scores, row["seconds"])

            if val_loader is None:
                continue  # nothing to select on: the final weights are saved after the loop
            if val_ll < best - 1e-4:
                best, bad_epochs = val_ll, 0
                self.on_improve(row, self.eval_model)  # checkpoint the best epoch so far
                self.logger.info("  new best val_log_loss %.4f -> checkpoint saved", best)
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.patience:
                    self.logger.info("Early stopping: no improvement for %d epochs.", bad_epochs)
                    break
        if val_loader is None:
            self.on_improve(history[-1], self.eval_model)  # 100%-data mode: keep the final (EMA) weights
            self.logger.info("Trained %d epochs on all images -> checkpoint saved", n_epochs)
        return history

    def _train_one_epoch(self, loader, optimizer, scheduler, scaler, epoch: int, steps_per_epoch: int) -> float:
        self.model.train()
        accum = self.cfg.accum_steps
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=self.device)
        n_seen = 0

        for i, (x, y) in enumerate(loader):
            if i >= steps_per_epoch * accum:
                break  # skip an incomplete accumulation group at the end of the epoch
            x = x.to(self.device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(self.device, non_blocking=True)
            n = len(y)

            # Mixed precision: fp16 forward/backward halves activation memory on the RTX 3060.
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                loss = self.criterion(self.model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {i}.")

            # Gradient accumulation: several small batches act as one large one within 6 GB.
            scaler.scale(loss / accum).backward()
            loss_sum += loss.detach() * n
            n_seen += n

            if (i + 1) % accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # guards against spikes
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step = (i + 1) // accum
                if self.ema is not None:
                    self.ema.update(self.model, step=(epoch - 1) * steps_per_epoch + step)
                if step % self.log_every == 0:
                    self.logger.info(
                        "  epoch %d step %d/%d | loss %.4f", epoch, step, steps_per_epoch, (loss_sum / n_seen).item()
                    )
        return float((loss_sum / max(1, n_seen)).item())
