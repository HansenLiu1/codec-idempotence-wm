"""Latent extraction, NMSE and validation metrics for the clean room."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..data.clevrer import FRAMES
from ..models.predictor import (
    CONTEXT_FRAMES,
    SUPERVISE_END,
    SUPERVISE_START,
)


@torch.no_grad()
def encode_frames(codec, frames: np.ndarray, batch: int = 8) -> torch.Tensor:
    """uint8 ``[N,H,W,3]`` -> CPU float ``[N,C,16,16]``."""
    out = []
    for start in range(0, len(frames), batch):
        chunk = torch.from_numpy(
            np.ascontiguousarray(frames[start:start + batch]))
        chunk = chunk.permute(0, 3, 1, 2).to(codec.device, non_blocking=True)
        chunk = chunk.float().div_(255.0).clamp_(0.0, 1.0)
        out.append(codec.encode(chunk).cpu())
    return torch.cat(out)


def latent_of(pixels: np.ndarray, codec, encode_batch: int = 8,
              frame_batch: int = 32, size: int = 256) -> torch.Tensor:
    """uint8 ``[N,8,H,W,3]`` -> CPU float ``[N,8,C,16,16]``."""
    latents = torch.empty(
        (len(pixels), FRAMES, codec.channels, codec.hw, codec.hw),
        dtype=torch.float32)
    for start in range(0, len(pixels), encode_batch):
        chunk = pixels[start:start + encode_batch]
        flat = np.ascontiguousarray(chunk.reshape(-1, size, size, 3))
        encoded = encode_frames(codec, flat, frame_batch)
        latents[start:start + len(chunk)] = encoded.reshape(
            len(chunk), FRAMES, codec.channels, codec.hw, codec.hw)
    return latents


@torch.no_grad()
def channel_std(codec, plan, load_group: Callable[..., np.ndarray], *,
                encode_batch: int = 8, frame_batch: int = 32,
                size: int = 256) -> torch.Tensor:
    """Per-channel latent std over a fixed clip sample (the NMSE sigma)."""
    total = torch.zeros(codec.channels, dtype=torch.float64)
    total_sq = torch.zeros(codec.channels, dtype=torch.float64)
    count = 0
    for start in range(0, len(plan), encode_batch):
        chunk = load_group(plan[start:start + encode_batch], size=size)
        latents = latent_of(chunk, codec, encode_batch, frame_batch, size)
        values = latents.double()
        total += values.sum(dim=(0, 1, 3, 4))
        total_sq += (values * values).sum(dim=(0, 1, 3, 4))
        count += (values.shape[0] * values.shape[1]
                  * values.shape[3] * values.shape[4])
    if count == 0:
        raise RuntimeError("cannot compute NMSE std from an empty plan")
    mean = total / count
    variance = (total_sq / count - mean * mean).clamp_min(1e-8)
    return torch.sqrt(variance).float().clamp_min(1e-3)


def masked_nmse(pred: torch.Tensor, target: torch.Tensor,
                valid: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-channel NMSE over clip-position pairs selected by ``valid``."""
    scale = sigma.to(pred.device, pred.dtype).view(1, 1, -1, 1, 1)
    squared = ((pred - target) / scale).pow(2)
    mask = valid[:, :, None, None, None].expand_as(squared)
    if not bool(mask.any()):
        raise RuntimeError("batch has no valid supervised positions")
    return (squared * mask).sum() / mask.sum()


@torch.inference_mode()
def evaluate_latent(model, latents: torch.Tensor, valid: np.ndarray,
                    sigma: torch.Tensor, chunk: int = 16,
                    device: str = "cuda") -> dict[str, float]:
    """Teacher-forced latent metrics on CPU latents."""
    model.eval()
    valid_t = torch.as_tensor(valid, dtype=torch.bool, device=device)
    squares = copies = nmse_sum = 0.0
    cosine_sum = ratio_sum = 0.0
    mask_weight = sample_weight = 0.0
    for start in range(0, latents.shape[0], chunk):
        piece = latents[start:start + chunk].to(device)
        keep = valid_t[start:start + chunk]
        target = piece[:, SUPERVISE_START:SUPERVISE_END]
        source = piece[:, SUPERVISE_START - 1:SUPERVISE_END - 1]
        pred = model(piece[:, :CONTEXT_FRAMES], return_all=True)[
            :, SUPERVISE_START - 1:SUPERVISE_END - 1]
        squared = (pred - target).pow(2)
        copy_squared = (source - target).pow(2)
        mask = keep[:, :, None, None, None].expand_as(squared)
        squares += float((squared * mask).double().sum())
        copies += float((copy_squared * mask).double().sum())
        scale = sigma.to(device, pred.dtype).view(1, 1, -1, 1, 1)
        nmse_sum += float((((pred - target) / scale).pow(2) * mask)
                          .double().sum())
        mask_weight += float(mask.sum())
        pred_delta = (pred - source).flatten(2)
        true_delta = (target - source).flatten(2)
        cosine = F.cosine_similarity(pred_delta, true_delta, dim=2)
        ratio = (pred_delta.norm(dim=2)
                 / true_delta.norm(dim=2).clamp_min(1e-8))
        weight = keep.to(torch.float64)
        cosine_sum += float((cosine.double() * weight).sum())
        ratio_sum += float((ratio.double() * weight).sum())
        sample_weight += float(weight.sum())
    model.train()
    return {
        "nmse": nmse_sum / max(mask_weight, 1.0),
        "latent_mse": squares / max(mask_weight, 1.0),
        "copy_latent_mse": copies / max(mask_weight, 1.0),
        "delta_cosine": cosine_sum / max(sample_weight, 1.0),
        "delta_ratio": ratio_sum / max(sample_weight, 1.0),
    }


def lr_at(step: int, base: float, warmup: int, total: int,
          min_frac: float) -> float:
    floor = base * min_frac
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    if total <= warmup:
        return base
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (base - floor) * cosine


__all__ = [
    "channel_std",
    "encode_frames",
    "evaluate_latent",
    "latent_of",
    "lr_at",
    "masked_nmse",
]
