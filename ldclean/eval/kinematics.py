"""Object segmentation and NCC displacement probes.

These are evaluation-only, not training losses.  A real frame is segmented by
difference from a median-filtered background; each object box is tracked into
another frame by normalized cross-correlation with subpixel refinement.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as nnf
from scipy import ndimage

from ..models.predictor import SUPERVISE_START


def objects(image: torch.Tensor, threshold: float = 0.08,
            min_area: int = 40) -> list[tuple[int, int, int, int]]:
    """Boxes of connected foreground regions in a ``[3,H,W]`` frame.

    The frame is expected in [0,1].  Boxes touching the border are dropped.
    """
    size = image.shape[-1]
    img = image.permute(1, 2, 0).detach().cpu().numpy()
    small = nnf.interpolate(image[None].float(), size=64, mode="area")[0]
    bg_small = ndimage.median_filter(
        small.permute(1, 2, 0).cpu().numpy(), size=(21, 21, 1), mode="nearest")
    bg = nnf.interpolate(
        torch.from_numpy(bg_small).permute(2, 0, 1)[None],
        size=size, mode="bilinear", align_corners=False)[0]
    diff = np.abs(img - bg.permute(1, 2, 0).numpy()).max(-1)
    mask = ndimage.binary_opening(diff > threshold, iterations=1)
    labels, _ = ndimage.label(mask)
    boxes: list[tuple[int, int, int, int]] = []
    for index, sl in enumerate(ndimage.find_objects(labels)):
        if sl is None or (labels[sl] == index + 1).sum() < min_area:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if y0 <= 2 or x0 <= 2 or y1 >= size - 2 or x1 >= size - 2:
            continue
        boxes.append((y0, y1, x0, x1))
    return boxes


def _refine(m1: float, m0: float, p1: float) -> float:
    denom = m1 - 2 * m0 + p1
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (m1 - p1) / denom, -0.5, 0.5))


def shift(a: torch.Tensor, b: torch.Tensor, box: Sequence[int], *,
          radius: int = 24, margin: int = 6, device: str = "cuda",
          return_score: bool = False):
    """Displacement of the content of ``a`` inside ``box``, found in ``b``.

    Both frames are ``[3,H,W]`` in [0,1].  Returns ``(dy, dx)`` and, when
    requested, the normalized cross-correlation peak.
    """
    size = a.shape[-1]
    y0, y1, x0, x1 = (int(v) for v in box)
    y0, x0 = max(0, y0 - margin), max(0, x0 - margin)
    y1, x1 = min(size, y1 + margin), min(size, x1 + margin)
    template = a[:, y0:y1, x0:x1].to(device).float()
    height, width = template.shape[1:]
    padded = nnf.pad(b[None].to(device).float(), (radius,) * 4,
                     mode="replicate")[0]
    window = padded[:, y0:y1 + 2 * radius, x0:x1 + 2 * radius]
    centred = template - template.mean((1, 2), keepdim=True)
    num = nnf.conv2d(window[None], centred[None])[0, 0]
    ones = torch.ones(1, 1, height, width, device=device)
    s1 = nnf.conv2d(window[:, None], ones)[:, 0]
    s2 = nnf.conv2d(window.pow(2)[:, None], ones)[:, 0]
    var = (s2 - s1.pow(2) / (height * width)).sum(0).clamp_min(1e-8)
    ncc = (num / torch.sqrt(var * centred.pow(2).sum())).cpu()
    span = 2 * radius + 1
    i, j = divmod(int(ncc.argmax()), span)
    dy = (_refine(float(ncc[i - 1, j]), float(ncc[i, j]),
                  float(ncc[i + 1, j]))
          if 0 < i < span - 1 else 0.0)
    dx = (_refine(float(ncc[i, j - 1]), float(ncc[i, j]),
                  float(ncc[i, j + 1]))
          if 0 < j < span - 1 else 0.0)
    vector = np.array([i - radius + dy, j - radius + dx], dtype=float)
    if return_score:
        return vector, float(ncc[i, j])
    return vector


def median_ci(values: Iterable[float], mask: Iterable[bool],
              videos: Iterable[int], *, draws: int = 1000,
              seed: int = 0) -> dict[str, float | list[float] | None]:
    """Median with a 95% interval from resampling whole videos."""
    values = np.asarray(list(values), dtype=float)
    mask = np.asarray(list(mask), dtype=bool)
    videos = np.asarray(list(videos), dtype=int)
    if values.size == 0 or not mask.any():
        return {"value": None, "ci": None}
    point = float(np.median(values[mask]))
    unique = np.unique(videos)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(draws):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        keep = np.isin(videos, chosen) & mask
        if keep.any():
            samples.append(float(np.median(values[keep])))
    if not samples:
        return {"value": point, "ci": None}
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"value": point, "ci": [float(low), float(high)]}


def norm(values: np.ndarray) -> np.ndarray:
    return np.linalg.norm(values, axis=1)


def position_kinematics(pred_frames: torch.Tensor, real: torch.Tensor,
                        scenes: Sequence[int],
                        params: Mapping[str, object],
                        device: str) -> dict[str, object]:
    """Object kinematics for every supervised position.

    Objects are segmented in the real ``x_{t-1}`` and tracked into
    ``pred_frames[b, p]``.  ``params`` is the experiment's ``eval`` section;
    it supplies the NCC window and bootstrap settings.
    """
    radius = int(params["radius"])
    margin = int(params["margin"])
    threshold = float(params["threshold"])
    min_area = int(params["min_area"])
    draws = int(params["bootstrap_draws"])
    seed = int(params["bootstrap_seed"])
    rng = np.random.default_rng(seed)
    positions = pred_frames.shape[1]
    rows: dict[str, list[object]] = {
        "clip": [], "position": [], "video": [],
        "v_real": [], "s_real": [], "back": [], "ctrl": [],
        "v": [], "s": [],
    }
    for b in range(real.shape[0]):
        for p in range(positions):
            t = SUPERVISE_START + p
            prev = real[b, t - 1]
            prev2 = real[b, t - 2]
            now = real[b, t]
            ctrl = (now + float(rng.uniform(-0.05, 0.05))).clamp(0.0, 1.0)
            for box in objects(prev, threshold=threshold, min_area=min_area):
                v_real, s_real = shift(
                    prev, now, box, radius=radius, margin=margin,
                    device=device, return_score=True)
                back = shift(prev, prev2, box, radius=radius, margin=margin,
                             device=device)
                ctrl_v = shift(prev, ctrl, box, radius=radius, margin=margin,
                               device=device)
                v_pred, s_pred = shift(
                    prev, pred_frames[b, p], box, radius=radius,
                    margin=margin, device=device, return_score=True)
                rows["clip"].append(int(b))
                rows["position"].append(int(p))
                rows["video"].append(int(scenes[b]))
                rows["v_real"].append(v_real)
                rows["s_real"].append(s_real)
                rows["back"].append(back)
                rows["ctrl"].append(ctrl_v)
                rows["v"].append(v_pred)
                rows["s"].append(s_pred)
    arrays = {
        key: np.asarray(rows[key], dtype=float)
        for key in ("v_real", "back", "ctrl", "v")
    }
    arrays["clip"] = np.asarray(rows["clip"], dtype=int)
    arrays["position"] = np.asarray(rows["position"], dtype=int)
    arrays["video"] = np.asarray(rows["video"], dtype=int)
    arrays["s_real"] = np.asarray(rows["s_real"], dtype=float)
    arrays["s"] = np.asarray(rows["s"], dtype=float)

    v_real = arrays["v_real"].reshape(-1, 2)
    back = arrays["back"].reshape(-1, 2)
    ctrl = arrays["ctrl"].reshape(-1, 2)
    v_pred = arrays["v"].reshape(-1, 2)
    speed = norm(v_real)
    clean = norm(ctrl - v_real) < 0.5
    candidate = (speed > 1.0) | (norm(back) > 1.0)
    moving = candidate & clean
    fast = moving & (speed > 2.0)
    ratio = norm(v_pred) / np.maximum(speed, 1e-6)
    relative = norm(v_pred - v_real) / np.maximum(speed, 1e-6)
    v_norm = norm(v_pred)
    cosine = np.where(
        v_norm > 1e-2,
        (v_pred * v_real).sum(1) / np.maximum(v_norm * speed, 1e-6), 0.0)
    velocity_error = norm(v_pred - v_real)

    summaries: dict[str, object] = {}
    for p in range(positions):
        sel = arrays["position"] == p
        videos = arrays["video"][sel]
        entry: dict[str, object] = {
            "t": SUPERVISE_START + p,
            "objects": int(sel.sum()),
            "moving": int((moving & sel).sum()),
            "fast": int((fast & sel).sum()),
        }
        if not sel.any():
            summaries[str(p)] = entry
            continue
        moving_p = moving[sel]
        fast_p = fast[sel]
        entry["speed_ratio_median"] = median_ci(
            ratio[sel], moving_p, videos, draws=draws, seed=seed)
        entry["relative_velocity_error_median"] = median_ci(
            relative[sel], moving_p, videos, draws=draws, seed=seed)
        entry["direction_cosine_median"] = median_ci(
            cosine[sel], fast_p, videos, draws=draws, seed=seed)
        entry["velocity_error_median"] = median_ci(
            velocity_error[sel], moving_p, videos, draws=draws, seed=seed)
        summaries[str(p)] = entry
    return summaries


__all__ = ["median_ci", "norm", "objects", "position_kinematics", "shift"]
