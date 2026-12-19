"""Action-conditioned same-model rollouts and cross-encoder handoff."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, FRAMESKIP, SIZE, SUPERVISE_START,
)
from .metrics import (
    bootstrap_stat, masks_from_rgb, segmentation_metrics, summarize_rows,
)

PIXEL_KEYS = ("l1", "mse", "psnr", "copy_psnr")
BASE_KEYS = (
    "latent_mse", "copy_latent_mse", "nmse", "mse_copy_ratio",
    "step_cos_realprev", "step_ratio_realprev",
    "step_cos_generated", "step_ratio_generated",
    "tblock_iou", "tblock_centroid_err_px", "agent_centroid_err_px",
)
FEEDBACK_KEYS = (
    "feedback_latent_mse", "feedback_nmse", "feedback_ratio", "feedback_cos",
)
DETECTION_KEYS = ("tblock_detected", "agent_detected")


def _cossim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=1)


def _ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.norm(dim=1) / b.norm(dim=1).clamp_min(1e-8)


def _new_rows(*, feedback: bool) -> dict[str, list[Any]]:
    keys = ["clip", "video", "position", "t", *BASE_KEYS, *PIXEL_KEYS]
    if feedback:
        keys += list(FEEDBACK_KEYS)
    keys += list(DETECTION_KEYS)
    return {key: [] for key in keys}


def _append_row(rows: dict[str, list[Any]], **values: Any) -> None:
    for key in rows:
        rows[key].append(values.get(key))


def _pixel_once(pixels_uint8: np.ndarray, clip: int, frame: int,
                device: str) -> torch.Tensor:
    arr = pixels_uint8[clip, frame]
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
    return tensor.float().div_(255.0).to(device)


def _gt_masks(gt_cache: dict[tuple[int, int], dict[str, Any]] | None,
              pixels: np.ndarray, clip: int, frame: int
              ) -> dict[str, Any]:
    if gt_cache is None:
        return masks_from_rgb(pixels[clip, frame])
    key = (int(clip), int(frame))
    cached = gt_cache.get(key)
    if cached is None:
        cached = masks_from_rgb(pixels[clip, frame])
        gt_cache[key] = cached
    return cached


def _seg_row(pred_image: torch.Tensor, pixels: np.ndarray, clip: int,
             frame: int, gt_cache) -> dict[str, Any]:
    gt = _gt_masks(gt_cache, pixels, clip, frame)
    return segmentation_metrics(pred_image, None, gt_masks=gt)


@torch.inference_mode()
def rollout_rows(model, codec, arm: str, *, pixels: np.ndarray,
                 latents: torch.Tensor, actions: torch.Tensor,
                 episodes: Sequence[int], sigma: torch.Tensor,
                 gt_cache: dict | None = None, batch: int = 16,
                 device: str = "cuda", horizon_frames: int = 10) -> dict[str, list[Any]]:
    """Sampling-free action-conditioned rollout for all 256 val episodes.

    ``arm`` must be ``"latent"`` or a pixel-feedback arm name.  For a pixel
    arm the current decoder weights in ``codec`` are used; for ``"latent"``
    the current decoder weights are used only for rendering evaluation.
    Returns rows for positions ``p = 0..horizon_frames-1`` (``t = 3..``).
    """
    model.eval()
    codec.model.decoder.eval()
    pixel_arm = arm != "latent"
    rows = _new_rows(feedback=pixel_arm)
    n = len(latents)
    actions = actions.float()
    hw = int(codec.hw)
    channels = int(codec.channels)
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        size_b = stop - start
        ids = list(range(start, stop))
        target_latents = latents[start:stop].to(device).float()
        state_seq = torch.empty((size_b, 13, channels, hw, hw),
                                device=device, dtype=torch.float32)
        state_seq[:, :3] = target_latents[:, :3]
        for p in range(horizon_frames):
            m = SUPERVISE_START + p
            length = min(m, 7)
            history = state_seq[:, m - length:m]
            act = actions[start:stop, m - length:m].to(device)
            pred = model(history, act)
            target = target_latents[:, m]
            source = target_latents[:, m - 1]
            prev_state = state_seq[:, m - 1]
            if pixel_arm:
                image = codec.decode(pred).float().clamp(0.0, 1.0)
                feedback = codec.encode(image)
                next_state = feedback
            else:
                image = codec.decode(pred).float().clamp(0.0, 1.0)
                feedback = None
                next_state = pred
            state_seq[:, m] = next_state
            scale = sigma.to(device, pred.dtype).view(1, -1, 1, 1)
            diff = pred - target
            copy_diff = source - target
            latent_mse = diff.pow(2).flatten(1).mean(1).cpu()
            copy_mse = copy_diff.pow(2).flatten(1).mean(1).cpu()
            nmse = (diff / scale).pow(2).flatten(1).mean(1).cpu()
            step_real = (target - source).flatten(1)
            step_from_real = (pred - source).flatten(1)
            step_generated = (pred - prev_state).flatten(1)
            cos_real = _cossim(step_from_real, step_real).cpu()
            ratio_real = _ratio(step_from_real, step_real).cpu()
            cos_gen = _cossim(step_generated, step_real).cpu()
            ratio_gen = _ratio(step_generated, step_real).cpu()
            if pixel_arm:
                drift = (feedback - pred).flatten(1)
                fb_mse = drift.pow(2).mean(1).cpu()
                fb_nmse = ((feedback - pred) / scale).pow(2).flatten(1).mean(1).cpu()
                fb_ratio = _ratio(drift, step_real).cpu()
                fb_cos = _cossim(drift, step_real).cpu()
            for b in range(size_b):
                clip = start + b
                truth = _pixel_once(pixels, clip, m, device)
                mse_p = float((image[b] - truth).pow(2).mean())
                l1_p = float((image[b] - truth).abs().mean())
                copy_pix = _pixel_once(pixels, clip, m - 1, device)
                copy_mse_p = float((copy_pix - truth).pow(2).mean())
                seg = _seg_row(image[b], pixels, clip, m, gt_cache)
                values = {
                    "clip": clip,
                    "video": int(episodes[clip]),
                    "position": p,
                    "t": m,
                    "latent_mse": float(latent_mse[b]),
                    "copy_latent_mse": float(copy_mse[b]),
                    "nmse": float(nmse[b]),
                    "mse_copy_ratio": float(
                        latent_mse[b] / max(float(copy_mse[b]), 1e-12)),
                    "l1": l1_p,
                    "mse": mse_p,
                    "psnr": 10.0 * math.log10(1.0 / max(mse_p, 1e-12)),
                    "copy_psnr": 10.0 * math.log10(
                        1.0 / max(copy_mse_p, 1e-12)),
                    "step_cos_realprev": float(cos_real[b]),
                    "step_ratio_realprev": float(ratio_real[b]),
                    "step_cos_generated": float(cos_gen[b]),
                    "step_ratio_generated": float(ratio_gen[b]),
                    "tblock_iou": seg["tblock_iou"],
                    "tblock_centroid_err_px": (
                        seg["tblock_centroid_err_px"]
                        if seg["tblock_centroid_err_px"] is not None
                        else float("nan")),
                    "agent_centroid_err_px": (
                        seg["agent_centroid_err_px"]
                        if seg["agent_centroid_err_px"] is not None
                        else float("nan")),
                    "tblock_detected": seg["tblock_detected"],
                    "agent_detected": seg["agent_detected"],
                }
                if pixel_arm:
                    values.update({
                        "feedback_latent_mse": float(fb_mse[b]),
                        "feedback_nmse": float(fb_nmse[b]),
                        "feedback_ratio": float(fb_ratio[b]),
                        "feedback_cos": float(fb_cos[b]),
                    })
                _append_row(rows, **values)
    return rows


def subset_rows(rows: Mapping[str, list[Any]],
                positions: Sequence[int]) -> dict[str, list[Any]]:
    keep = [i for i, p in enumerate(rows["position"])
            if int(p) in set(int(x) for x in positions)]
    return {key: [values[i] for i in keep] for key, values in rows.items()}


def _ratio_of_medians(summary: dict[str, Any], key_a: str,
                      key_b: str) -> float | None:
    entry = summary.get("overall", {})
    a = entry.get(key_a)
    b = entry.get(key_b)
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    av, bv = a.get("value"), b.get("value")
    if av is None or bv is None or abs(float(bv)) < 1e-12:
        return None
    return float(av) / float(bv)


def summarize_rollout(rows: Mapping[str, list[Any]], *,
                      positions: Sequence[int],
                      draws: int = BOOTSTRAP_DRAWS,
                      seed: int = BOOTSTRAP_SEED,
                      pixel: bool = True) -> dict[str, Any]:
    sub = subset_rows(rows, positions)
    keys = list(BASE_KEYS) + list(PIXEL_KEYS)
    if pixel:
        keys += list(FEEDBACK_KEYS)
    summary = summarize_rows(
        sub, keys=keys, positions=positions, detection_keys=DETECTION_KEYS,
        draws=draws, seed=seed)
    for block in [summary["overall"], *summary["steps"].values()]:
        block["mse_over_copy"] = None
        block["self_mse_over_copy"] = None
        if isinstance(block.get("latent_mse"), dict) and isinstance(
                block.get("copy_latent_mse"), dict):
            a = block["latent_mse"].get("value")
            b = block["copy_latent_mse"].get("value")
            if a is not None and b:
                block["mse_over_copy"] = float(a) / float(b)
                block["self_mse_over_copy"] = float(a) / float(b)
        for detect_key in DETECTION_KEYS:
            detect = block.get(detect_key)
            if isinstance(detect, dict):
                block[f"{detect_key}_rate"] = detect.get("value")
        block["mask_detect_rate"] = (
            block.get("tblock_detected", {}).get("value")
            if isinstance(block.get("tblock_detected"), dict) else None)
    return summary


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm() * b.norm())
    if denom < 1e-12:
        return 0.0
    return float((a * b).sum() / denom)


def _ratio_t(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a.norm() / b.norm().clamp_min(1e-8))


@torch.inference_mode()
def giver_pixels_at3(model, codec, latents: torch.Tensor,
                     actions: torch.Tensor, *, batch: int = 16,
                     device: str = "cuda") -> torch.Tensor:
    """Predict t=3 with the giver's frozen F0 and decode with its decoder."""
    out: list[torch.Tensor] = []
    model.eval()
    for start in range(0, len(latents), batch):
        stop = min(len(latents), start + batch)
        z = latents[start:stop].to(device)[:, :3]
        act = actions[start:stop, :3].to(device)
        pred = model(z, act)
        image = codec.decode(pred).float().clamp(0.0, 1.0)
        out.append(image.cpu().half())
    return torch.cat(out)


@torch.inference_mode()
def handoff_cross_rows(
        receiver_model, receiver_codec, *, pixels: np.ndarray,
        receiver_latents_gt: torch.Tensor, actions: torch.Tensor,
        giver_pixels: torch.Tensor, episodes: Sequence[int],
        sigma: torch.Tensor, gt_cache: dict | None = None,
        batch: int = 16, device: str = "cuda",
        horizon_frames: int = 10) -> dict[str, list[Any]]:
    """Receiver continuation after a t=3 giver pixel handoff.

    Collects rows for continuation positions ``p = 1..horizon_frames-1``
    (``t = 4..3+horizon_frames-1``).  Positions are aligned with the
    same-model rollout rows.
    """
    receiver_model.eval()
    receiver_codec.model.decoder.eval()
    rows = _new_rows(feedback=True)
    n = len(receiver_latents_gt)
    actions = actions.float()
    channels = int(receiver_codec.channels)
    hw = int(receiver_codec.hw)
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        size_b = stop - start
        gt = receiver_latents_gt[start:stop].to(device).float()
        state_seq = torch.empty((size_b, 13, channels, hw, hw),
                                device=device, dtype=torch.float32)
        state_seq[:, :3] = gt[:, :3]
        # Receiver re-encodes the giver's t=3 pixel frame.
        giver_px = giver_pixels[start:stop].to(device).float()
        cross_state = receiver_codec.encode(giver_px)
        state_seq[:, 3] = cross_state
        for p in range(1, horizon_frames):
            m = SUPERVISE_START + p
            length = min(m, 7)
            history = state_seq[:, m - length:m]
            act = actions[start:stop, m - length:m].to(device)
            pred = receiver_model(history, act)
            target = gt[:, m]
            source = gt[:, m - 1]
            prev_state = state_seq[:, m - 1]
            image = receiver_codec.decode(pred).float().clamp(0.0, 1.0)
            feedback = receiver_codec.encode(image)
            state_seq[:, m] = feedback
            scale = sigma.to(device, pred.dtype).view(1, -1, 1, 1)
            diff = pred - target
            copy_diff = source - target
            latent_mse = diff.pow(2).flatten(1).mean(1).cpu()
            copy_mse = copy_diff.pow(2).flatten(1).mean(1).cpu()
            nmse = (diff / scale).pow(2).flatten(1).mean(1).cpu()
            step_real = (target - source).flatten(1)
            step_from_real = (pred - source).flatten(1)
            step_generated = (pred - prev_state).flatten(1)
            drift = (feedback - pred).flatten(1)
            fb_mse = drift.pow(2).mean(1).cpu()
            fb_nmse = ((feedback - pred) / scale).pow(2).flatten(1).mean(1).cpu()
            fb_ratio = _ratio(drift, step_real).cpu()
            fb_cos = _cossim(drift, step_real).cpu()
            for b in range(size_b):
                clip = start + b
                truth = _pixel_once(pixels, clip, m, device)
                mse_p = float((image[b] - truth).pow(2).mean())
                l1_p = float((image[b] - truth).abs().mean())
                copy_pix = _pixel_once(pixels, clip, m - 1, device)
                copy_mse_p = float((copy_pix - truth).pow(2).mean())
                # Cross injection metrics at t=3 (stored separately if needed)
                seg = _seg_row(image[b], pixels, clip, m, gt_cache)
                values = {
                    "clip": clip,
                    "video": int(episodes[clip]),
                    "position": p,
                    "t": m,
                    "latent_mse": float(latent_mse[b]),
                    "copy_latent_mse": float(copy_mse[b]),
                    "nmse": float(nmse[b]),
                    "mse_copy_ratio": float(
                        latent_mse[b] / max(float(copy_mse[b]), 1e-12)),
                    "l1": l1_p,
                    "mse": mse_p,
                    "psnr": 10.0 * math.log10(1.0 / max(mse_p, 1e-12)),
                    "copy_psnr": 10.0 * math.log10(
                        1.0 / max(copy_mse_p, 1e-12)),
                    "step_cos_realprev": float(_cossim(step_from_real, step_real)[b]),
                    "step_ratio_realprev": float(_ratio(step_from_real, step_real)[b]),
                    "step_cos_generated": float(_cossim(step_generated, step_real)[b]),
                    "step_ratio_generated": float(_ratio(step_generated, step_real)[b]),
                    "tblock_iou": seg["tblock_iou"],
                    "tblock_centroid_err_px": (
                        seg["tblock_centroid_err_px"]
                        if seg["tblock_centroid_err_px"] is not None
                        else float("nan")),
                    "agent_centroid_err_px": (
                        seg["agent_centroid_err_px"]
                        if seg["agent_centroid_err_px"] is not None
                        else float("nan")),
                    "tblock_detected": seg["tblock_detected"],
                    "agent_detected": seg["agent_detected"],
                    "feedback_latent_mse": float(fb_mse[b]),
                    "feedback_nmse": float(fb_nmse[b]),
                    "feedback_ratio": float(fb_ratio[b]),
                    "feedback_cos": float(fb_cos[b]),
                }
                _append_row(rows, **values)
    return rows


__all__ = [
    "BASE_KEYS", "DETECTION_KEYS", "FEEDBACK_KEYS", "PIXEL_KEYS",
    "giver_pixels_at3", "handoff_cross_rows", "rollout_rows", "subset_rows",
    "summarize_rollout",
]
