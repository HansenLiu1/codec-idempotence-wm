"""Latent, pixel, bootstrap and Push-T segmentation metrics."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, FRAMESKIP, SIZE, SUPERVISE_POSITIONS,
    SUPERVISE_START,
)

# Deterministic RGB thresholds for the Push-T renderer (calibrated in Phase 0)
AGENT_MIN_B_DIFF = 85.0
AGENT_MIN_B_MINUS_G = 50.0
AGENT_MIN_B = 160.0
TB_MIN_B_MINUS_R = 12.0
TB_MAX_B_MINUS_R = 95.0
TB_MIN_B_MINUS_G = 0.0
TB_MAX_B_MINUS_G = 55.0
TB_MIN_G_MINUS_R = 5.0
TB_MAX_G_MINUS_R = 55.0
TB_MIN_R = 70.0
TB_MAX_R = 230.0
TB_MIN_B = 110.0
TB_MAX_B = 245.0
TB_MIN_AREA = 100
AGENT_MIN_AREA = 20


# --------------------------------------------------------------------------
# Latent encoding
# --------------------------------------------------------------------------
@torch.no_grad()
def encode_clips(pixels: np.ndarray, codec, *, clip_batch: int = 8,
                 frame_batch: int = 32) -> torch.Tensor:
    """uint8 ``[N,F,256,256,3]`` -> CPU float32 ``[N,F,C,16,16]``."""
    n, frames = pixels.shape[0], pixels.shape[1]
    size = pixels.shape[2]
    channels = int(codec.channels)
    hw = int(codec.hw)
    out = torch.empty((n, frames, channels, hw, hw), dtype=torch.float32)
    for start in range(0, n, clip_batch):
        stop = min(n, start + clip_batch)
        flat = np.ascontiguousarray(pixels[start:stop].reshape(
            -1, size, size, 3))
        tensor = torch.from_numpy(flat).permute(0, 3, 1, 2).float().div_(255.0)
        encoded: list[torch.Tensor] = []
        for piece in tensor.split(frame_batch):
            encoded.append(codec.encode(piece.to(codec.device)).cpu())
        out[start:stop] = torch.cat(encoded).reshape(
            stop - start, frames, channels, hw, hw)
    return out


# --------------------------------------------------------------------------
# Whole-episode bootstrap helpers
# --------------------------------------------------------------------------
def bootstrap_stat(values: Iterable[float], videos: Iterable[int], *,
                   stat: str = "median", draws: int = BOOTSTRAP_DRAWS,
                   seed: int = BOOTSTRAP_SEED) -> dict[str, Any] | None:
    vals = np.asarray(list(values), dtype=float)
    vids = np.asarray(list(videos), dtype=int)
    if vals.size == 0:
        return None
    keep = np.isfinite(vals)
    vals, vids = vals[keep], vids[keep]
    if vals.size == 0:
        return None
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(vals))
    unique = np.unique(vids)
    groups = [vals[vids == item] for item in unique]
    lengths = {len(group) for group in groups}
    rng = np.random.default_rng(seed)
    if len(lengths) == 1:
        width = len(groups[0])
        matrix = np.stack(groups, axis=0)  # [E, L]
        idx = rng.integers(0, len(unique), size=(draws, len(unique)))
        sampled = matrix[idx].reshape(draws, len(unique) * width)
        if np.isfinite(sampled).all():
            samples = (np.median(sampled, axis=1) if stat == "median"
                       else np.mean(sampled, axis=1))
        else:
            samples = (np.nanmedian(sampled, axis=1) if stat == "median"
                       else np.nanmean(sampled, axis=1))
    else:
        samples = np.empty(draws, dtype=np.float64)
        for draw in range(draws):
            chosen = rng.integers(0, len(unique), size=len(unique))
            pooled = np.concatenate([groups[i] for i in chosen])
            samples[draw] = float(fn(pooled))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"value": point, "ci": [float(low), float(high)],
            "n": int(vals.size), "n_episodes": int(len(unique))}


def summarize_rows(rows: Mapping[str, list[Any]], *, keys: Sequence[str],
                   positions: Sequence[int], episode_key: str = "video",
                   detection_keys: Sequence[str] = (),
                   draws: int = BOOTSTRAP_DRAWS,
                   seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    pos = np.asarray(rows["position"], dtype=int)
    vids = np.asarray(rows[episode_key], dtype=int)

    def entry(selection: np.ndarray, t: int | None = None
              ) -> dict[str, Any]:
        chunk: dict[str, Any] = {"n": int(selection.sum())}
        if t is not None:
            chunk["t"] = int(t)
        for key in keys:
            values = [rows[key][i] for i in np.nonzero(selection)[0]]
            chunk[key] = bootstrap_stat(
                values, vids[selection], stat="median", draws=draws, seed=seed)
        for key in detection_keys:
            values = np.asarray(
                [float(rows[key][i]) for i in np.nonzero(selection)[0]],
                dtype=float)
            chunk[key] = bootstrap_stat(
                values, vids[selection], stat="mean", draws=draws, seed=seed)
        return chunk

    steps: dict[str, Any] = {}
    for p in positions:
        steps[str(p)] = entry(pos == p, t=SUPERVISE_START + int(p))
    overall = entry(np.ones(len(pos), dtype=bool))
    return {"steps": steps, "overall": overall}


# --------------------------------------------------------------------------
# Teacher-forced action-conditioned latent evaluation
# --------------------------------------------------------------------------
@torch.inference_mode()
def teacher_forced_rows(model, latents: torch.Tensor, actions: torch.Tensor,
                        sigma: torch.Tensor, *, episodes: Sequence[int],
                        device: str = "cuda", chunk: int = 16) -> dict[str, list[Any]]:
    """Per-clip/per-position rows for frames 3..7 on an 8-frame clip set."""
    model.eval()
    rows: dict[str, list[Any]] = {
        key: [] for key in (
            "clip", "video", "episode", "position", "t", "latent_mse",
            "copy_latent_mse", "nmse", "mse_copy_ratio", "delta_cos",
            "delta_ratio", "pred_delta_norm", "true_delta_norm")
    }
    latents = latents[:, :8]
    actions = actions[:, :7]
    for start in range(0, len(latents), chunk):
        stop = min(len(latents), start + chunk)
        piece = latents[start:stop].to(device)
        act = actions[start:stop].to(device)
        target = piece[:, SUPERVISE_START:SUPERVISE_START + SUPERVISE_POSITIONS]
        source = piece[:, SUPERVISE_START - 1:SUPERVISE_START - 1
                       + SUPERVISE_POSITIONS]
        pred = model(piece[:, :7], act, return_all=True)[
            :, SUPERVISE_START - 1:SUPERVISE_START - 1 + SUPERVISE_POSITIONS]
        scale = sigma.to(device, pred.dtype).view(1, 1, -1, 1, 1)
        diff = pred - target
        copy = source - target
        lmse = diff.pow(2).flatten(2).mean(2).cpu()
        cmse = copy.pow(2).flatten(2).mean(2).cpu()
        nmse = (diff / scale).pow(2).flatten(2).mean(2).cpu()
        pred_delta = (pred - source).flatten(2)
        true_delta = (target - source).flatten(2)
        cosine = F.cosine_similarity(pred_delta, true_delta, dim=2).cpu()
        pred_norm = pred_delta.norm(dim=2).cpu()
        true_norm = true_delta.norm(dim=2).cpu()
        ratio = pred_norm / true_norm.clamp_min(1e-8)
        for b in range(stop - start):
            clip_index = start + b
            episode = int(episodes[clip_index])
            for p in range(SUPERVISE_POSITIONS):
                rows["clip"].append(clip_index)
                rows["video"].append(episode)
                rows["episode"].append(episode)
                rows["position"].append(p)
                rows["t"].append(SUPERVISE_START + p)
                rows["latent_mse"].append(float(lmse[b, p]))
                rows["copy_latent_mse"].append(float(cmse[b, p]))
                rows["nmse"].append(float(nmse[b, p]))
                rows["mse_copy_ratio"].append(
                    float(lmse[b, p] / max(float(cmse[b, p]), 1e-12)))
                rows["delta_cos"].append(float(cosine[b, p]))
                rows["delta_ratio"].append(float(ratio[b, p]))
                rows["pred_delta_norm"].append(float(pred_norm[b, p]))
                rows["true_delta_norm"].append(float(true_norm[b, p]))
    model.train()
    return rows


def teacher_forced_summary(rows: Mapping[str, list[Any]], *,
                           draws: int = BOOTSTRAP_DRAWS,
                           seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    keys = ("latent_mse", "copy_latent_mse", "nmse", "mse_copy_ratio",
            "delta_cos", "delta_ratio")
    summary = summarize_rows(
        rows, keys=keys, positions=range(SUPERVISE_POSITIONS),
        draws=draws, seed=seed)
    # Aggregate pooled values for gate checks.
    def pooled(key: str) -> float:
        values = np.asarray(rows[key], dtype=float)
        return float(np.mean(values))
    aggregate = {
        "latent_mse_mean": pooled("latent_mse"),
        "copy_latent_mse_mean": pooled("copy_latent_mse"),
        "nmse_mean": pooled("nmse"),
        "delta_cos_mean": pooled("delta_cos"),
        "delta_ratio_mean": pooled("delta_ratio"),
        "delta_ratio_median": float(np.median(np.asarray(
            rows["delta_ratio"], dtype=float))),
    }
    aggregate["mse_copy_ratio_of_means"] = (
        aggregate["latent_mse_mean"]
        / max(aggregate["copy_latent_mse_mean"], 1e-12))
    aggregate["mse_copy_ratio_median"] = summary["overall"][
        "mse_copy_ratio"]["value"]
    if "pred_delta_norm" in rows and len(rows["pred_delta_norm"]) == len(
            rows["delta_ratio"]):
        aggregate["step_norm_ratio"] = float(
            np.mean(rows["pred_delta_norm"])
            / max(float(np.mean(rows["true_delta_norm"])), 1e-12))
    summary["aggregate"] = aggregate
    return summary


# --------------------------------------------------------------------------
# Deterministic Push-T segmentation
# --------------------------------------------------------------------------
def _record_to_numpy(image: Any) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu().float()
        if tensor.ndim == 3 and tensor.shape[0] == 3:
            arr = (tensor.permute(1, 2, 0).numpy() * 255.0).round()
            return np.clip(arr, 0, 255).astype(np.uint8)
        raise ValueError(f"unsupported tensor image shape {tuple(tensor.shape)}")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"unsupported image shape {arr.shape}")


def _largest_component(mask: np.ndarray, min_area: int) -> np.ndarray:
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    if int(areas[best - 1]) < int(min_area):
        return np.zeros_like(mask, dtype=bool)
    return labels == best


def masks_from_rgb(image: Any) -> dict[str, Any]:
    """RGB uint8 frame (or float CHW tensor in [0,1]) -> masks and centroids."""
    img = _record_to_numpy(image)
    r = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    b = img[..., 2].astype(np.int16)
    agent_raw = ((b > AGENT_MIN_B) & ((b - r) > AGENT_MIN_B_DIFF)
                 & ((b - g) > AGENT_MIN_B_MINUS_G))
    green = ((g - r) >= 35) & ((g - b) >= 35) & (g >= 130)
    tblock_raw = (
        ((b - r) >= TB_MIN_B_MINUS_R) & ((b - r) <= TB_MAX_B_MINUS_R)
        & ((b - g) >= TB_MIN_B_MINUS_G) & ((b - g) <= TB_MAX_B_MINUS_G)
        & ((g - r) >= TB_MIN_G_MINUS_R) & ((g - r) <= TB_MAX_G_MINUS_R)
        & (r >= TB_MIN_R) & (r <= TB_MAX_R)
        & (b >= TB_MIN_B) & (b <= TB_MAX_B)
        & (~agent_raw) & (~green)
    )
    agent = _largest_component(agent_raw, AGENT_MIN_AREA)
    tblock = _largest_component(tblock_raw, TB_MIN_AREA)
    return {
        "agent_mask": agent,
        "tblock_mask": tblock,
        "green_mask": green,
        "agent_centroid": _centroid(agent),
        "tblock_centroid": _centroid(tblock),
        "agent_area": int(agent.sum()),
        "tblock_area": int(tblock.sum()),
    }


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float((a & b).sum() / union)


def _dist(a: tuple[float, float] | None,
          b: tuple[float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def segmentation_metrics(pred_image: Any, gt_image: Any,
                         gt_masks: Mapping[str, Any] | None = None
                         ) -> dict[str, Any]:
    gt = gt_masks if gt_masks is not None else masks_from_rgb(gt_image)
    pred = masks_from_rgb(pred_image)
    t_err = _dist(pred["tblock_centroid"], gt["tblock_centroid"])
    a_err = _dist(pred["agent_centroid"], gt["agent_centroid"])
    return {
        "tblock_iou": _iou(pred["tblock_mask"], gt["tblock_mask"]),
        "tblock_centroid_err_px": t_err,
        "agent_centroid_err_px": a_err,
        "tblock_detected": 1.0 if pred["tblock_centroid"] is not None else 0.0,
        "agent_detected": 1.0 if pred["agent_centroid"] is not None else 0.0,
        "tblock_area": pred["tblock_area"],
        "agent_area": pred["agent_area"],
    }


def calibrate_segmentation(data, plan: Sequence[Mapping[str, Any]],
                           out_dir, *, frame_size: int = SIZE,
                           n_episodes: int = 16) -> dict[str, Any]:
    """Validate thresholds on 16 GT trajectories against states.pth."""
    from pathlib import Path

    subset = list(plan)[:int(n_episodes)]
    pixels = data.load_pixels([dict(item) for item in subset])
    scale = float(frame_size) / 512.0
    agent_errors: list[float] = []
    block_errors_raw: list[float] = []
    block_centroids: list[np.ndarray] = []
    block_positions: list[np.ndarray] = []
    angles: list[float] = []
    areas_t: list[int] = []
    areas_a: list[int] = []
    frames_checked = 0
    no_tblock = 0
    no_agent = 0
    overlays: list[np.ndarray] = []
    for clip_index, item in enumerate(subset):
        ep = int(item["episode"])
        start = int(item["start"])
        n_frames = int(item["frames"])
        indices = [start + k * FRAMESKIP for k in range(n_frames)]
        states = data.states[ep, indices].numpy()
        for k in range(n_frames):
            frame = pixels[clip_index, k]
            masks = masks_from_rgb(frame)
            frames_checked += 1
            areas_t.append(masks["tblock_area"])
            areas_a.append(masks["agent_area"])
            exp_agent = (float(states[k, 0]) * scale,
                         float(states[k, 1]) * scale)
            err_a = _dist(masks["agent_centroid"], exp_agent)
            if err_a is None:
                no_agent += 1
            else:
                agent_errors.append(err_a)
            if masks["tblock_centroid"] is None:
                no_tblock += 1
            else:
                c = np.asarray(masks["tblock_centroid"], dtype=float)
                exp_block = np.asarray([states[k, 2] * scale,
                                        states[k, 3] * scale], dtype=float)
                block_centroids.append(c)
                block_positions.append(exp_block)
                angles.append(float(states[k, 4]))
                block_errors_raw.append(float(
                    np.linalg.norm(c - exp_block)))
            # Collect overlays for the 4x2 self-check panel.
            if clip_index < 8 and k == n_frames // 2:
                overlay = frame.copy()
                overlay[masks["tblock_mask"]] = (
                    0.55 * overlay[masks["tblock_mask"]]
                    + 0.45 * np.array([220, 60, 60]))
                overlay[masks["agent_mask"]] = (
                    0.35 * overlay[masks["agent_mask"]]
                    + 0.65 * np.array([30, 80, 240]))
                cv2.putText(overlay, f"ep{ep} k{k}", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (20, 20, 20), 1, cv2.LINE_AA)
                overlays.append(overlay)

    # Fit a rigid local offset between body position and mask centroid:
    # centroid = body_pos + R(theta) @ c_local (fit also a sign-flipped theta).
    def fit_offset(theta_sign: float):
        if len(block_centroids) < 3:
            return None
        delta = np.asarray(block_centroids) - np.asarray(block_positions)
        theta = np.asarray(angles) * theta_sign
        ct, st = np.cos(theta), np.sin(theta)
        n = len(theta)
        # dx = a ct - b st ; dy = a st + b ct
        A = np.zeros((2 * n, 2), dtype=float)
        y = np.zeros(2 * n, dtype=float)
        A[:n, 0] = ct
        A[:n, 1] = -st
        y[:n] = delta[:, 0]
        A[n:, 0] = st
        A[n:, 1] = ct
        y[n:] = delta[:, 1]
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ sol
        residual = np.linalg.norm((pred - y).reshape(2, n).T, axis=1)
        return sol, residual, theta_sign

    fits = [fit_offset(1.0), fit_offset(-1.0)]
    fits = [item for item in fits if item is not None]
    if fits:
        sol, residual, theta_sign = min(
            fits, key=lambda item: float(np.sqrt(np.mean(item[1] ** 2))))
        block_fit = {
            "theta_sign": float(theta_sign),
            "local_offset_xy": [float(sol[0]), float(sol[1])],
            "centroid_err_rms_px": float(np.sqrt(np.mean(residual ** 2))),
            "centroid_err_mean_px": float(np.mean(residual)),
            "centroid_err_p99_px": float(np.percentile(residual, 99)),
            "centroid_err_max_px": float(np.max(residual)),
        }
    else:
        block_fit = {"error": "not enough block centroids"}

    def stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
            "n": int(arr.size),
        }

    result = {
        "thresholds": {
            "agent": {"min_b": AGENT_MIN_B,
                      "min_b_minus_r": AGENT_MIN_B_DIFF,
                      "min_b_minus_g": AGENT_MIN_B_MINUS_G,
                      "min_area": AGENT_MIN_AREA},
            "tblock": {"b_minus_r": [TB_MIN_B_MINUS_R, TB_MAX_B_MINUS_R],
                       "b_minus_g": [TB_MIN_B_MINUS_G, TB_MAX_B_MINUS_G],
                       "g_minus_r": [TB_MIN_G_MINUS_R, TB_MAX_G_MINUS_R],
                       "r": [TB_MIN_R, TB_MAX_R],
                       "b": [TB_MIN_B, TB_MAX_B],
                       "min_area": TB_MIN_AREA},
            "green": {"g_minus_r": 35, "g_minus_b": 35, "g_min": 130},
            "component_selection": "largest connected component",
        },
        "episodes_calibrated": len(subset),
        "frames_checked": frames_checked,
        "tblock_missing_frames": no_tblock,
        "agent_missing_frames": no_agent,
        "tblock_detect_rate": float(1.0 - no_tblock / max(frames_checked, 1)),
        "agent_detect_rate": float(1.0 - no_agent / max(frames_checked, 1)),
        "agent_centroid_err_vs_state_px": stats(agent_errors),
        "tblock_centroid_err_raw_vs_state_px": stats(block_errors_raw),
        "tblock_centroid_err_fitted_vs_state_px": block_fit,
        "tblock_area_px": stats(areas_t),
        "agent_area_px": stats(areas_a),
        "max_tblock_area_fraction": float(max(areas_t) / (frame_size ** 2)),
        "max_agent_area_fraction": float(max(areas_a) / (frame_size ** 2)),
        "state_coordinate_scale": scale,
        "pass": {
            "agent_centroid_lt_3px": bool(
                stats(agent_errors)["mean"] < 3.0),
            "tblock_centroid_fitted_lt_3px": bool(
                block_fit.get("centroid_err_rms_px", 99.0) < 3.0),
            "no_large_false_positive": bool(
                max(areas_t) / (frame_size ** 2) < 0.10
                and max(areas_a) / (frame_size ** 2) < 0.10),
        },
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 4x2 overlay panel from 8 selected GT frames.
    panels = []
    for overlay in overlays[:8]:
        small = cv2.resize(overlay, (frame_size, frame_size))
        panels.append(small)
    while len(panels) < 8:
        panels.append(np.full((frame_size, frame_size, 3), 255, dtype=np.uint8))
    top = np.concatenate(panels[:4], axis=1)
    bottom = np.concatenate(panels[4:8], axis=1)
    panel = np.concatenate([top, bottom], axis=0)
    cv2.imwrite(str(out_dir / "segmentation_selfcheck.png"),
                cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    return result


__all__ = [
    "bootstrap_stat", "calibrate_segmentation", "encode_clips",
    "masks_from_rgb", "segmentation_metrics", "summarize_rows",
    "teacher_forced_rows", "teacher_forced_summary",
]
