"""Teacher-forced one-step evaluation of a trained NMSE predictor.

Reads the ``f_nmse.final`` prerequisite, re-runs the frozen codec and F on the
validation plan, and writes latent, pixel and kinematic metrics.  No training
happens here and no frames are written to disk.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    POSITIONS,
    entry_valid_mask,
    load_group,
    make_filtered_plan,
    plan_digest,
)
from ..errors import ExecutionError
from ..eval.kinematics import position_kinematics
from ..models.predictor import (
    CONTEXT_FRAMES,
    SUPERVISE_END,
    SUPERVISE_START,
)
from ..runner import RunnerContext
from ..training.latents import evaluate_latent, latent_of
from ..util import write_json
from .common import (
    decode_latents,
    load_predictor,
    merge_params,
    pixel_stats,
    reject_unknown,
    requirement_path,
    resolve_device,
)

DEFAULTS: dict[str, Any] = {
    "data": {
        "stride": 4,
        "size": 256,
        "eval_seed": 20261128,
        "clips": 256,
        "offset": 0,
        "include_entry": False,
    },
    "eval": {
        "batch": 64,
        "encode_batch": 8,
        "frame_batch": 32,
        "decode_chunk": 8,
        "device": "cuda",
        "radius": 24,
        "margin": 6,
        "threshold": 0.08,
        "min_area": 40,
        "bootstrap_draws": 1000,
        "bootstrap_seed": 0,
    },
}


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    return merge_params(base, override)


def _unknown(section: str, values: Mapping[str, Any],
             allowed: set[str]) -> None:
    reject_unknown("eval_single_step", section, values, allowed)


def _params(ctx: RunnerContext) -> dict[str, Any]:
    params = _merge(DEFAULTS, ctx.params)
    _unknown("data", params["data"],
             {"stride", "size", "eval_seed", "clips", "offset",
              "include_entry"})
    _unknown("eval", params["eval"],
             {"batch", "encode_batch", "frame_batch", "decode_chunk",
              "device", "radius", "margin", "threshold", "min_area",
              "bootstrap_draws", "bootstrap_seed"})
    if int(params["data"]["size"]) != 256:
        raise ExecutionError("eval_single_step currently requires size == 256")
    if int(params["data"]["clips"]) <= 0:
        raise ExecutionError("eval_single_step.data.clips must be positive")
    if int(params["data"]["offset"]) < 0:
        raise ExecutionError("eval_single_step.data.offset must be >= 0")
    if int(params["eval"]["bootstrap_draws"]) < 0:
        raise ExecutionError("bootstrap_draws must be >= 0")
    return params


@torch.no_grad()
def _predict_positions(model, latents: torch.Tensor, *,
                       batch: int, device: str) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for start in range(0, latents.shape[0], batch):
        piece = latents[start:start + batch].to(device)
        predicted = model(piece[:, :CONTEXT_FRAMES], return_all=True)[
            :, SUPERVISE_START - 1:SUPERVISE_END - 1]
        out.append(predicted.cpu())
    return torch.cat(out)


@torch.no_grad()
def run(ctx: RunnerContext) -> dict[str, Any]:
    params = _params(ctx)
    data_params = params["data"]
    eval_params = params["eval"]
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("eval_single_step requires a codec selector")
    seed = ctx.job.seed
    if seed is None:
        raise ExecutionError("eval_single_step requires a seed selector")
    checkpoint = requirement_path(ctx, "f_nmse.final")
    outputs = {item.id: item.path for item in ctx.job.produces}
    if "eval.single_step.metrics" not in outputs:
        raise ExecutionError("catalog does not declare eval.single_step.metrics")

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data_params["stride"])
    size = int(data_params["size"])
    device = resolve_device("eval_single_step", eval_params)
    started = time.time()
    cv2.setNumThreads(1)
    try:
        state, model, sigma = load_predictor(checkpoint, codec_name, device)
        # The checkpoint must match the catalog codec and channels.
        codec = build_codec(codec_name, ctx.config.external, device=device,
                            resolution=size)
        if codec.channels != int(state["channels"]):
            raise ExecutionError(
                f"codec channels {codec.channels} != checkpoint "
                f"{state['channels']}")

        total = int(data_params["offset"]) + int(data_params["clips"])
        plan = make_filtered_plan(
            total, "validation", int(data_params["eval_seed"]),
            stride, root)[int(data_params["offset"]):]
        valid = entry_valid_mask(plan,
                                 include_entry=bool(data_params["include_entry"]))
        print(f"eval {codec_name} seed {seed}: {len(plan)} clips, "
              f"{int((~valid).sum())} supervision positions masked", flush=True)
        pixels = load_group(plan, stride, size)
        codec.to_accel()
        latents = latent_of(pixels, codec, int(eval_params["encode_batch"]),
                            int(eval_params["frame_batch"]), size)
        real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).float()
                / 255.0)
        del pixels
        gc.collect()
        torch.cuda.empty_cache()

        latent_metrics = evaluate_latent(
            model, latents, valid, sigma, chunk=int(eval_params["batch"]),
            device=device)
        pred_latents = _predict_positions(
            model, latents, batch=int(eval_params["batch"]), device=device)
        pred_frames = decode_latents(
            codec, pred_latents, decode_chunk=int(eval_params["decode_chunk"]),
            positions=POSITIONS)

        target_frames = real[:, SUPERVISE_START:SUPERVISE_END]
        floor_frames = codec.roundtrip(
            target_frames.flatten(0, 1),
            chunk=int(eval_params["decode_chunk"])).reshape(
                len(plan), POSITIONS, 3, size, size).cpu()
        copy_frames = real[:, SUPERVISE_START - 1:SUPERVISE_END - 1]

        def masked_stats(prediction: torch.Tensor, truth: torch.Tensor,
                         mask: np.ndarray) -> dict[str, Any]:
            count = int(mask.sum())
            if count == 0:
                return {"n": 0, "l1": None, "mse": None, "psnr": None}
            keep = torch.from_numpy(mask)
            return {"n": count, **pixel_stats(
                prediction[keep], truth[keep])}

        pixel_positions: list[dict[str, Any]] = []
        masks = [valid[:, p] for p in range(POSITIONS)]
        for p, mask in enumerate(masks):
            truth = target_frames[:, p]
            pixel_positions.append({
                "t": SUPERVISE_START + p,
                "pred": masked_stats(pred_frames[:, p], truth, mask),
                "copy": masked_stats(copy_frames[:, p], truth, mask),
                "codec_floor": masked_stats(floor_frames[:, p], truth, mask),
            })

        # Overall pixel metrics use exactly the same entry mask as the latent
        # metrics; per-position means would silently up-weight positions with
        # many valid clips.
        keep = torch.from_numpy(valid.reshape(-1))
        overall_pred = pred_frames.reshape(
            -1, 3, size, size)[keep]
        overall_truth = target_frames.reshape(
            -1, 3, size, size)[keep]
        overall_copy = copy_frames.reshape(
            -1, 3, size, size)[keep]
        overall_floor = floor_frames.reshape(
            -1, 3, size, size)[keep]
        pixel_overall: dict[str, Any] = {"n": int(keep.sum())}
        if bool(keep.any()):
            stats = {
                "pred": pixel_stats(overall_pred, overall_truth),
                "copy": pixel_stats(overall_copy, overall_truth),
                "codec_floor": pixel_stats(overall_floor, overall_truth),
            }
            for name, values in stats.items():
                for key in ("l1", "mse", "psnr"):
                    pixel_overall[f"{name}_{key}"] = values[key]
        else:
            for name in ("pred", "copy", "codec_floor"):
                for key in ("l1", "mse", "psnr"):
                    pixel_overall[f"{name}_{key}"] = None

        scenes = [spec.scene for spec in plan]
        kinematics = position_kinematics(
            pred_frames, real, scenes, eval_params, device)
        metrics = {
            "schema_version": 1,
            "experiment": "eval_single_step",
            "job": ctx.job.key,
            "codec": codec_name,
            "seed": int(seed),
            "checkpoint": str(checkpoint),
            "checkpoint_step": int(state.get("step", 0)),
            "data": {
                "clips": len(plan),
                "videos": len(set(scenes)),
                "positions": POSITIONS,
                "plan_sha256": plan_digest(plan),
                "entry_masked": int((~valid).sum()),
                "stride": stride,
            },
            "latent": latent_metrics,
            "pixel": {
                "per_position": pixel_positions,
                "overall": pixel_overall,
            },
            "kinematics": kinematics,
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(outputs["eval.single_step.metrics"], metrics)
        print(f"wrote {outputs['eval.single_step.metrics']} in "
              f"{time.time() - started:.0f}s", flush=True)
        return {
            "latent_nmse": latent_metrics.get("nmse"),
            "pixel_psnr": pixel_overall.get("pred_psnr"),
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["run"]
