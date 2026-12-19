"""Shared data and codec setup for the C2 probes.

Both probes run without a trained F: they only need the frozen codec and the
validation clips.  The NMSE scale is derived from the probe clips themselves
so the probe stays independent of an ``f_nmse`` checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..codecs.raev2 import Codec
from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    ClipSpec,
    entry_valid_mask,
    load_group,
    make_filtered_plan,
)
from ..errors import ExecutionError
from ..eval.features import DecoderFeatureDistance
from ..eval.probe import sigma_from_latents
from ..runner import RunnerContext
from ..training.latents import latent_of
from .common import merge_params, reject_unknown, resolve_device

DATA_DEFAULTS: dict[str, Any] = {
    "stride": 4,
    "size": 256,
    "eval_seed": 20261128,
    "clips": 16,
    "offset": 0,
    "include_entry": False,
}

COMMON_DEFAULTS: dict[str, Any] = {
    "device": "cuda",
    "encode_batch": 8,
    "frame_batch": 32,
    "layers": [6, 12, 18, 24, 27],
    "weights": [0.1, 0.3, 0.3, 0.2, 0.1],
    "quantize": False,
    "bootstrap_draws": 1000,
    "bootstrap_seed": 0,
}


@dataclass
class Prepared:
    codec: Codec
    plan: list[ClipSpec]
    latents: torch.Tensor
    real: torch.Tensor
    valid: np.ndarray
    sigma: torch.Tensor
    distance: DecoderFeatureDistance
    device: str
    scenes: list[int]


def params(ctx: RunnerContext, experiment: str, section: str,
           defaults: Mapping[str, Any],
           extra: set[str]) -> tuple[dict[str, Any], dict[str, Any],
                                     dict[str, Any]]:
    merged = merge_params(
        {"data": DATA_DEFAULTS, "common": COMMON_DEFAULTS,
         section: dict(defaults)},
        ctx.params)
    reject_unknown(experiment, "data", merged["data"],
                   {"stride", "size", "eval_seed", "clips", "offset",
                    "include_entry"})
    reject_unknown(experiment, "common", merged["common"],
                   {"device", "encode_batch", "frame_batch", "layers",
                    "weights", "quantize", "bootstrap_draws",
                    "bootstrap_seed"})
    reject_unknown(experiment, section, merged[section], extra)
    data = merged["data"]
    common = merged["common"]
    if int(data["size"]) != 256:
        raise ExecutionError(f"{experiment} currently requires size == 256")
    if int(data["clips"]) <= 0:
        raise ExecutionError(f"{experiment}.data.clips must be positive")
    if int(data["offset"]) < 0:
        raise ExecutionError(f"{experiment}.data.offset must be >= 0")
    for key in ("encode_batch", "frame_batch"):
        if int(common[key]) <= 0:
            raise ExecutionError(f"{experiment}.common.{key} must be positive")
    if int(common["bootstrap_draws"]) < 0:
        raise ExecutionError("bootstrap_draws must be >= 0")
    if len(common["layers"]) != len(common["weights"]):
        raise ExecutionError("layers and weights must have the same length")
    if abs(sum(float(w) for w in common["weights"]) - 1.0) > 1e-6:
        raise ExecutionError("weights must sum to 1")
    return merged, merged[section], common


def prepare(ctx: RunnerContext, data: Mapping[str, Any],
            common: Mapping[str, Any]) -> Prepared:
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError(f"{ctx.job.experiment} requires a codec selector")
    size = int(data["size"])
    stride = int(data["stride"])
    device = resolve_device(ctx.job.experiment, common)
    root = Path(ctx.config.external["clevrer_root"])
    total = int(data["offset"]) + int(data["clips"])
    plan = make_filtered_plan(
        total, "validation", int(data["eval_seed"]), stride,
        root)[int(data["offset"]):]
    valid = entry_valid_mask(
        plan, include_entry=bool(data["include_entry"]))
    codec = build_codec(codec_name, ctx.config.external, device=device,
                        resolution=size)
    codec.to_accel()
    pixels = load_group(plan, stride, size)
    latents = latent_of(pixels, codec, int(common["encode_batch"]),
                       int(common["frame_batch"]), size)
    real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).float()
            / 255.0)
    del pixels
    sigma = sigma_from_latents(latents)
    distance = DecoderFeatureDistance(
        codec,
        layers=tuple(int(index) for index in common["layers"]),
        weights=tuple(float(weight) for weight in common["weights"]))
    return Prepared(
        codec=codec, plan=plan, latents=latents, real=real, valid=valid,
        sigma=sigma, distance=distance, device=device,
        scenes=[spec.scene for spec in plan])


def valid_positions(valid: np.ndarray) -> list[tuple[int, int]]:
    rows, positions = np.nonzero(valid)
    return [(int(row), int(position)) for row, position in zip(rows, positions)]


__all__ = [
    "COMMON_DEFAULTS",
    "DATA_DEFAULTS",
    "Prepared",
    "params",
    "prepare",
    "valid_positions",
]
