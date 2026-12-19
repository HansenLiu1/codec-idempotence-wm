"""Shared helpers for experiment runners.

Only mechanics live here: parameter merging, prerequisite lookup, device
resolution, predictor loading and latent decoding.  Metric definitions stay
with the experiment that owns them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..data.clevrer import FILTER_VERSION
from ..errors import ExecutionError
from ..models.predictor import Predictor
from ..runner import RunnerContext


def merge_params(base: Mapping[str, Any],
                 override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge_params(result[key], value)
        else:
            result[key] = value
    return result


def reject_unknown(experiment: str, section: str,
                   values: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ExecutionError(
            f"{experiment}.{section}: unknown key(s) {unknown}; "
            f"allowed {sorted(allowed)}")


def requirement_path(ctx: RunnerContext, artifact_id: str) -> Path:
    for state in ctx.job.requirements:
        if (state.requirement.kind == "artifact"
                and state.requirement.ref == artifact_id
                and state.artifact is not None):
            return state.artifact.path
    raise ExecutionError(f"no resolved prerequisite artifact {artifact_id}")


def resolve_device(experiment: str, section: Mapping[str, Any]) -> str:
    device = str(section.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ExecutionError(
            f"{experiment} requested CUDA but it is unavailable")
    return device


def load_predictor(checkpoint: Path, codec_name: str, device: str):
    """Rebuild F from a ``f_nmse.final`` checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("codec") != codec_name:
        raise ExecutionError(
            f"checkpoint codec {state.get('codec')!r} does not match "
            f"selector {codec_name!r}")
    filter_version = state.get("data", {}).get("filter_version")
    if filter_version != FILTER_VERSION:
        raise ExecutionError(
            f"checkpoint {checkpoint} uses filter_version "
            f"{filter_version!r}; current is {FILTER_VERSION}.  Retrain the "
            f"predictor with the current event filter before evaluation.")
    model_params = state.get("params", {}).get("model", {})
    channels = int(state["channels"])
    hw = int(state.get("hw", 16))
    heads = int(model_params.get("heads") or max(1, channels // 64))
    model = Predictor(
        dim=channels, hw=hw, depth=int(model_params.get("depth", 6)),
        heads=heads, time_pos=bool(model_params.get("time_pos", False)))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    sigma = state["sigma"].float()
    return state, model, sigma


def load_decoder(codec, path: Path, codec_name: str, role: str) -> int:
    """Load a fine-tuned decoder state dict into ``codec``; return its step."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("codec") != codec_name:
        raise ExecutionError(
            f"{role} decoder {path} was trained for {state.get('codec')!r}, "
            f"not {codec_name!r}")
    filter_version = state.get("filter_version")
    if filter_version != FILTER_VERSION:
        raise ExecutionError(
            f"{role} decoder {path} uses filter_version {filter_version!r}; "
            f"current is {FILTER_VERSION}.  Retrain the decoder with the "
            f"current event filter before evaluation.")
    if int(state.get("channels", -1)) != codec.channels:
        raise ExecutionError(
            f"{role} decoder channels {state.get('channels')} != "
            f"{codec.channels}")
    if int(state.get("hw", -1)) != codec.hw:
        raise ExecutionError(
            f"{role} decoder hw {state.get('hw')} != {codec.hw}")
    decoder = codec.model.decoder
    saved = state["decoder"]
    current = decoder.state_dict()
    missing = sorted(set(current) - set(saved))
    unexpected = sorted(set(saved) - set(current))
    if missing or unexpected:
        raise ExecutionError(
            f"{role} decoder keys mismatch: missing {missing[:5]}, "
            f"unexpected {unexpected[:5]}")
    decoder.load_state_dict(saved, strict=True)
    decoder.eval()
    return int(state.get("step", 0))


def pixel_stats(pred: torch.Tensor, truth: torch.Tensor) -> dict[str, float]:
    """Per-sample L1/MSE/PSNR, averaged over the batch."""
    mse = (pred - truth).pow(2).flatten(1).mean(1)
    l1 = (pred - truth).abs().flatten(1).mean(1)
    psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))
    return {
        "l1": float(l1.mean()),
        "mse": float(mse.mean()),
        "psnr": float(psnr.mean()),
    }


def decode_latents(codec, latents: torch.Tensor, *, decode_chunk: int,
                   positions: int) -> torch.Tensor:
    """``[N,P,C,16,16]`` -> CPU ``[N,P,3,H,W]`` in [0,1]."""
    out: list[torch.Tensor] = []
    for chunk in latents.split(decode_chunk):
        flat = chunk.flatten(0, 1)
        image = codec.decode(flat).float().clamp(0.0, 1.0)
        out.append(image.cpu().reshape(
            chunk.shape[0], positions, 3, image.shape[-2], image.shape[-1]))
    return torch.cat(out)


__all__ = [
    "decode_latents",
    "load_decoder",
    "load_predictor",
    "merge_params",
    "pixel_stats",
    "reject_unknown",
    "requirement_path",
    "resolve_device",
]
