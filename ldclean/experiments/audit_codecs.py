"""Per-codec reconstruction audit on natural frames and CLEVRER clips.

The audit is the validity gate for cross-codec comparisons: it measures the
codec floor, its brightness bias and the decoder key layout without involving
any predictor.  Natural frames come from a single ``.npz`` array (for example
a sampled Something-Something V2 subset), a video file, or a directory of
videos.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    entry_valid_mask,
    load_group,
    make_filtered_plan,
    plan_digest,
)
from ..errors import ExecutionError
from ..runner import RunnerContext
from ..training.latents import latent_of
from ..util import write_json
from .common import merge_params, reject_unknown, resolve_device

DEFAULTS: dict[str, Any] = {
    "data": {
        "clips": 64,
        "select": 4,
        "stride": 4,
        "size": 256,
        "eval_seed": 20261128,
        "natural_frames": 64,
    },
    "eval": {
        "batch": 16,
        "encode_batch": 8,
        "frame_batch": 32,
        "decode_chunk": 8,
        "device": "cuda",
    },
}


def params(ctx: RunnerContext) -> dict[str, Any]:
    merged = merge_params(DEFAULTS, ctx.params)
    reject_unknown("audit_codecs", "data", merged["data"],
                   {"clips", "select", "stride", "size", "eval_seed",
                    "natural_frames"})
    reject_unknown("audit_codecs", "eval", merged["eval"],
                   {"batch", "encode_batch", "frame_batch", "decode_chunk",
                    "device"})
    data = merged["data"]
    evaluation = merged["eval"]
    if int(data["size"]) != 256:
        raise ExecutionError("audit_codecs currently requires size == 256")
    for key in ("clips", "select", "stride", "natural_frames"):
        if int(data[key]) <= 0:
            raise ExecutionError(f"audit_codecs.data.{key} must be positive")
    if int(data["select"]) > int(data["clips"]):
        raise ExecutionError("audit_codecs.data.select must be <= clips")
    for key in ("batch", "encode_batch", "frame_batch", "decode_chunk"):
        if int(evaluation[key]) <= 0:
            raise ExecutionError(f"audit_codecs.eval.{key} must be positive")
    return merged


def _output_path(ctx: RunnerContext) -> Path:
    for item in ctx.job.produces:
        if item.id == "audit.codec.metrics":
            return item.path
    raise ExecutionError("catalog does not declare audit.codec.metrics")


def _as_frames(array: np.ndarray) -> np.ndarray:
    """Normalise an array to ``[N,H,W,3]`` uint8."""
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 3:
        array = array[None]
    elif array.ndim == 4 and array.shape[1] == 3 and array.shape[-1] != 3:
        array = array.transpose(0, 2, 3, 1)
    elif array.ndim == 5 and array.shape[-1] == 3:
        array = array.reshape(-1, *array.shape[-3:])
    elif array.ndim == 4 and array.shape[-1] == 3:
        pass
    else:
        raise ExecutionError(
            f"natural frames have unsupported shape {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        if float(array.max(initial=0.0)) <= 1.0 + 1e-6:
            array = array * 255.0
        array = np.clip(array, 0.0, 255.0).round().astype(np.uint8)
    return array


def _read_video(path: Path, size: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ExecutionError(f"cannot open natural video {path}")
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ExecutionError(f"cannot read first frame from {path}")
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def load_natural_frames(path: Path, size: int, limit: int) -> np.ndarray:
    """Load at most ``limit`` natural frames from an npz or video path."""
    if not path.exists():
        raise ExecutionError(f"natural asset not found: {path}")
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        key = "frames" if "frames" in data.files else data.files[0]
        frames = _as_frames(data[key])
    elif path.is_dir():
        videos = sorted([*path.rglob("*.webm"), *path.rglob("*.mp4")])
        if not videos:
            raise ExecutionError(f"no video files under {path}")
        frames = np.stack([_read_video(item, size)
                           for item in videos[:limit]])
    elif path.is_file():
        frames = _read_video(path, size)[None]
    else:
        raise ExecutionError(f"unsupported natural asset: {path}")
    if len(frames) == 0:
        raise ExecutionError(f"no natural frames loaded from {path}")
    frames = frames[:limit]
    if frames.shape[1] != size or frames.shape[2] != size:
        frames = np.stack([
            cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            for frame in frames])
    return np.ascontiguousarray(frames)


@torch.no_grad()
def _roundtrip(codec, frames: np.ndarray, *, encode_batch: int,
               decode_chunk: int, size: int) -> torch.Tensor:
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    out: list[torch.Tensor] = []
    for start in range(0, len(pixels), encode_batch):
        piece = pixels[start:start + encode_batch].to(codec.device)
        latents = codec.encode(piece)
        images = [
            codec.decode(chunk).float().clamp(0.0, 1.0)
            for chunk in latents.split(decode_chunk)
        ]
        out.append(torch.cat(images).cpu())
    return torch.cat(out)


def _pixel_metrics(image: torch.Tensor,
                   truth: torch.Tensor) -> dict[str, Any]:
    mse = (image - truth).pow(2).flatten(1).mean(1).clamp_min(1e-12)
    l1 = (image - truth).abs().flatten(1).mean(1)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return {
        "psnr_mean": float(psnr.mean()),
        "psnr_median": float(psnr.median()),
        "psnr_per_frame": [float(value) for value in psnr],
        "l1_mean": float(l1.mean()),
        "mse_mean": float(mse.mean()),
        "brightness_bias": float((image - truth).mean()),
    }


def pick_clips(real: torch.Tensor, plan, valid: np.ndarray,
               count: int) -> tuple[list[int], np.ndarray]:
    motion = (real[:, 1:] - real[:, :-1]).abs().mean(
        dim=(1, 2, 3, 4)).numpy()
    order = np.argsort(-motion)
    chosen: list[int] = []
    scenes: set[int] = set()
    for index in order:
        index = int(index)
        if not bool(valid[index].all()):
            continue
        scene = plan[index].scene
        if scene in scenes:
            continue
        chosen.append(index)
        scenes.add(scene)
        if len(chosen) == count:
            break
    # Small smoke plans may not contain enough fully valid clips.  The audit
    # only measures the codec floor, so entry positions are still usable.
    if len(chosen) < count:
        for index in order:
            index = int(index)
            if index in chosen:
                continue
            scene = plan[index].scene
            if scene in scenes:
                continue
            chosen.append(index)
            scenes.add(scene)
            if len(chosen) == count:
                break
    if len(chosen) < count:
        raise ExecutionError(
            f"only {len(chosen)} distinct-scene clips available; "
            f"need {count}")
    return chosen, motion


def run(ctx: RunnerContext) -> dict[str, Any]:
    merged = params(ctx)
    data = merged["data"]
    evaluation = merged["eval"]
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("audit_codecs requires a codec selector")
    output = _output_path(ctx)
    natural_path = ctx.asset_path("audit.natural_videos")
    if natural_path is None:
        natural_path = Path(ctx.config.external["natural_videos"])
    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data["stride"])
    size = int(data["size"])
    device = resolve_device("audit_codecs", evaluation)
    started = time.time()
    cv2.setNumThreads(1)
    try:
        codec = build_codec(codec_name, ctx.config.external, device=device,
                            resolution=size)
        frames_natural = load_natural_frames(
            natural_path, size, int(data["natural_frames"]))
        print(f"audit {codec_name}: {len(frames_natural)} natural frames, "
              f"{data['clips']} candidate CLEVRER clips", flush=True)
        natural_image = _roundtrip(
            codec, frames_natural,
            encode_batch=int(evaluation["encode_batch"]),
            decode_chunk=int(evaluation["decode_chunk"]), size=size)
        natural_truth = torch.from_numpy(frames_natural).permute(
            0, 3, 1, 2).float() / 255.0
        natural = _pixel_metrics(natural_image, natural_truth)

        plan = make_filtered_plan(
            int(data["clips"]), "validation", int(data["eval_seed"]),
            stride, root)
        valid = entry_valid_mask(plan)
        pixels = load_group(plan, stride, size)
        real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).float()
                / 255.0)
        chosen, motion = pick_clips(real, plan, valid, int(data["select"]))
        selected = [plan[index] for index in chosen]
        selected_real = real[chosen]
        latents = latent_of(pixels[chosen], codec,
                            int(evaluation["encode_batch"]),
                            int(evaluation["frame_batch"]), size)
        del pixels
        gc.collect()
        torch.cuda.empty_cache()

        chunks: list[torch.Tensor] = []
        flat = latents[:, 3:8].reshape(-1, codec.channels, codec.hw, codec.hw)
        for start in range(0, len(flat), int(evaluation["decode_chunk"])):
            piece = flat[start:start + int(evaluation["decode_chunk"])].to(
                codec.device)
            chunks.append(codec.decode(piece).float().clamp(0.0, 1.0).cpu())
        floor = torch.cat(chunks).reshape(
            len(chosen), 5, 3, size, size)
        truth = selected_real[:, 3:8]
        clevrer = _pixel_metrics(
            floor.reshape(-1, 3, size, size),
            truth.reshape(-1, 3, size, size))
        # Per-position and per-clip means of the same per-frame PSNR values.
        per_frame = torch.as_tensor(
            clevrer["psnr_per_frame"]).reshape(len(chosen), 5)
        clevrer["psnr_per_position"] = {
            str(position): float(per_frame[:, position].mean())
            for position in range(5)
        }
        clevrer["psnr_per_clip"] = [
            float(per_frame[index].mean()) for index in range(len(chosen))
        ]
        del natural_image, natural_truth, latents, floor, real, selected_real
        gc.collect()
        torch.cuda.empty_cache()

        metrics = {
            "schema_version": 1,
            "experiment": "audit_codecs",
            "job": ctx.job.key,
            "codec": codec_name,
            "data": {
                "natural_path": str(natural_path),
                "natural_frames": len(frames_natural),
                "clevrer_candidates": len(plan),
                "clevrer_selected": len(chosen),
                "clevrer_scenes": [int(plan[index].scene)
                                   for index in chosen],
                "clevrer_motion": [float(motion[index])
                                   for index in chosen],
                "plan_sha256": plan_digest(selected),
                "stride": stride,
                "size": size,
            },
            "natural": natural,
            "clevrer": clevrer,
            "decoder": {
                "keys": len(codec.model.decoder.state_dict()),
                "channels": codec.channels,
                "hw": codec.hw,
            },
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(output, metrics)
        print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
        return {
            "natural_psnr": natural["psnr_mean"],
            "clevrer_psnr": clevrer["psnr_mean"],
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["load_natural_frames", "params", "pick_clips", "run"]
