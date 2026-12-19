"""Autoregressive rollout policies and the metrics they feed.

Two feedback policies are implemented here:

* ``latent_rollout`` writes F's prediction straight back into the history;
* ``pixel_rollout`` decodes the prediction, re-encodes it with the frozen
  encoder and writes that latent back, which exposes the ``E(G(z))`` drift.

Both return CPU tensors; the caller decides when to score and discard them.
Frames are kept in float16 because they are only used for pixel and NCC
readouts, never written to disk.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from ..models.predictor import CONTEXT_FRAMES, SUPERVISE_START
from .kinematics import median_ci

ROW_META = ("clip", "video", "position")
ROW_KEYS = (
    "latent_mse",
    "copy_latent_mse",
    "nmse",
    "l1",
    "mse",
    "psnr",
    "copy_l1",
    "copy_mse",
    "copy_psnr",
    "step_cos_realprev",
    "step_ratio_realprev",
    "step_cos_generated",
    "step_ratio_generated",
)
FEEDBACK_KEYS = (
    "feedback_latent_mse",
    "feedback_nmse",
    "feedback_ratio",
    "feedback_cos",
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float((a * b).sum() / (na * nb))


def _ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a.norm() / b.norm().clamp_min(1e-8))


@torch.inference_mode()
def latent_rollout(model, history: torch.Tensor, steps: int) -> torch.Tensor:
    """``[B,3,C,h,w]`` -> ``[B,steps,C,h,w]`` with direct latent feedback."""
    out: list[torch.Tensor] = []
    for _ in range(steps):
        pred = model(history)
        out.append(pred)
        history = torch.cat([history, pred[:, None]], dim=1)[
            :, -CONTEXT_FRAMES:]
    return torch.stack(out, dim=1).cpu()


@torch.inference_mode()
def pixel_rollout(model, codec, history: torch.Tensor, steps: int, *,
                  decode_chunk: int = 8,
                  encode_chunk: int = 8) -> tuple[torch.Tensor, ...]:
    """Pixel-feedback rollout.

    Returns ``(predictions, frames, feedback)`` where ``predictions`` and
    ``feedback`` are CPU float32 latents and ``frames`` is CPU float16
    ``G(prediction)`` in [0,1].
    """
    preds: list[torch.Tensor] = []
    frames: list[torch.Tensor] = []
    feedbacks: list[torch.Tensor] = []
    for _ in range(steps):
        pred = model(history)
        images = [
            codec.decode(piece).float().clamp(0.0, 1.0)
            for piece in pred.split(decode_chunk)
        ]
        image = torch.cat(images)
        feedback = torch.cat([
            codec.encode(piece) for piece in image.split(encode_chunk)
        ])
        preds.append(pred.float().cpu())
        frames.append(image.cpu().half())
        feedbacks.append(feedback.float().cpu())
        history = torch.cat([history, feedback[:, None]], dim=1)[
            :, -CONTEXT_FRAMES:]
    return (torch.stack(preds, dim=1), torch.stack(frames, dim=1),
            torch.stack(feedbacks, dim=1))


def accumulate_rows(rows: dict[str, list[Any]], *, preds: torch.Tensor,
                    feedback: torch.Tensor | None, frames: torch.Tensor,
                    latents: torch.Tensor, real: torch.Tensor,
                    valid: np.ndarray, videos: Sequence[int],
                    sigma: torch.Tensor) -> None:
    """Append per-object rows for one batch of rollouts.

    ``preds`` is ``[B,P,C,h,w]`` CPU float; ``feedback`` is the latent that
    actually entered the history (``None`` for direct latent feedback);
    ``frames`` is ``[B,P,3,H,W]`` CPU; ``latents``, ``real`` and ``valid``
    are the matching batch slices.
    """
    batch, positions = preds.shape[:2]
    target_latents = latents[:batch, SUPERVISE_START:SUPERVISE_START + positions]
    source_latents = latents[
        :batch, SUPERVISE_START - 1:SUPERVISE_START - 1 + positions]
    target_frames = real[:batch, SUPERVISE_START:SUPERVISE_START + positions]
    scale = sigma.view(-1, 1, 1)
    for b in range(batch):
        for p in range(positions):
            if not bool(valid[b, p]):
                continue
            guess = preds[b, p].float()
            target = target_latents[b, p].float()
            source = source_latents[b, p].float()
            if p == 0:
                previous = source
            elif feedback is not None:
                previous = feedback[b, p - 1].float()
            else:
                previous = preds[b, p - 1].float()
            step_real = target - source
            step_from_real = guess - source
            step_generated = guess - previous

            truth = target_frames[b, p]
            image = frames[b, p].float()
            mse = float((image - truth).pow(2).mean())
            copy = real[b, SUPERVISE_START - 1 + p]
            copy_mse = float((copy - truth).pow(2).mean())
            copy_l1 = float((copy - truth).abs().mean())
            row = {
                "clip": int(b),
                "video": int(videos[b]),
                "position": int(p),
                "latent_mse": float((guess - target).pow(2).mean()),
                "copy_latent_mse": float((source - target).pow(2).mean()),
                "nmse": float(((guess - target) / scale).pow(2).mean()),
                "l1": float((image - truth).abs().mean()),
                "mse": mse,
                "psnr": 10.0 * float(np.log10(1.0 / max(mse, 1e-12))),
                "copy_l1": copy_l1,
                "copy_mse": copy_mse,
                "copy_psnr": 10.0 * float(
                    np.log10(1.0 / max(copy_mse, 1e-12))),
                "step_cos_realprev": _cosine(step_from_real, step_real),
                "step_ratio_realprev": _ratio(step_from_real, step_real),
                "step_cos_generated": _cosine(step_generated, step_real),
                "step_ratio_generated": _ratio(step_generated, step_real),
            }
            if feedback is not None:
                drift = feedback[b, p].float() - guess
                row["feedback_latent_mse"] = float(drift.pow(2).mean())
                row["feedback_nmse"] = float(
                    ((drift / scale).pow(2)).mean())
                row["feedback_ratio"] = _ratio(drift, step_real)
                row["feedback_cos"] = _cosine(drift, step_real)
            for key, value in row.items():
                rows[key].append(value)


def _pack(values: Sequence[float], videos: Sequence[int], *,
          draws: int, seed: int) -> dict[str, object]:
    if not values:
        return {"value": None, "ci": None}
    mask = np.ones(len(values), dtype=bool)
    return median_ci(values, mask, videos, draws=draws, seed=seed)


def summarize(rows: Mapping[str, list[Any]], positions: int, *,
              draws: int, seed: int) -> dict[str, Any]:
    """Per-position and overall medians with video-level bootstrap CIs."""
    keys = [key for key in ROW_KEYS if key in rows]
    keys += [key for key in FEEDBACK_KEYS if key in rows]
    clips = np.asarray(rows["clip"], dtype=int)
    pos = np.asarray(rows["position"], dtype=int)
    vids = np.asarray(rows["video"], dtype=int)

    def entry(selection: np.ndarray) -> dict[str, Any]:
        chunk: dict[str, Any] = {"n": int(selection.sum())}
        for key in keys:
            values = np.asarray(rows[key], dtype=float)[selection]
            chunk[key] = _pack(values.tolist(), vids[selection].tolist(),
                               draws=draws, seed=seed)
        return chunk

    steps: dict[str, Any] = {}
    for p in range(positions):
        chunk = entry(pos == p)
        chunk["t"] = SUPERVISE_START + p
        steps[str(p)] = chunk
    overall = entry(np.ones(len(clips), dtype=bool))
    return {"steps": steps, "overall": overall}


__all__ = [
    "FEEDBACK_KEYS",
    "ROW_KEYS",
    "ROW_META",
    "accumulate_rows",
    "latent_rollout",
    "pixel_rollout",
    "summarize",
]
