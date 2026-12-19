"""Shared helpers for loading the frozen formal CLEVRER artifacts."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    entry_valid_mask,
    load_group,
    make_filtered_plan,
    plan_digest,
)
from ..experiments.common import load_decoder, load_predictor
from ..training.latents import latent_of
from ..util import write_json
from .config import (
    CLIPS,
    CODECS,
    DEFAULT_EXTERNAL,
    ENTRY_MASKED,
    EVAL_SEED,
    PLAN_SHA256,
    SEED,
    SIZE,
    STRIDE,
    VIDEOS,
    calibration_path,
)


def resolve_external(root: Path, clevrer_root: str | None = None
                     ) -> dict[str, str]:
    """External asset roots from environment-aware defaults.

    ``root`` is accepted for API compatibility; asset locations are controlled
    by the environment variables and recommended ``data/`` layout documented in
    ``docs/assets.md``.
    """
    del root
    external = dict(DEFAULT_EXTERNAL)
    if clevrer_root:
        external["clevrer_root"] = str(clevrer_root)
    return external


def build_formal_plan(root: Path, external: Mapping[str, str]
                      ) -> tuple[list[Any], np.ndarray]:
    """Rebuild and verify the fixed 256-clip clean validation plan."""
    clevrer_root = Path(external["clevrer_root"])
    plan = make_filtered_plan(
        CLIPS, "validation", EVAL_SEED, STRIDE, clevrer_root)
    valid = entry_valid_mask(plan, include_entry=False)
    digest = plan_digest(plan)
    if len(plan) != CLIPS:
        raise RuntimeError(f"validation plan has {len(plan)} clips, expected {CLIPS}")
    if digest != PLAN_SHA256:
        raise RuntimeError(
            f"validation plan digest {digest} != locked {PLAN_SHA256}")
    videos = len({spec.scene for spec in plan})
    if videos != VIDEOS:
        raise RuntimeError(f"validation plan has {videos} videos, expected {VIDEOS}")
    masked = int((~valid).sum())
    if masked != ENTRY_MASKED:
        raise RuntimeError(
            f"entry mask has {masked} masked positions, expected {ENTRY_MASKED}")
    return plan, valid


def load_codec(codec_name: str, external: Mapping[str, str], *,
               device: str = "cuda", size: int = SIZE):
    codec = build_codec(codec_name, external, device=device, resolution=size)
    codec.to_accel()
    codec.model.requires_grad_(False)
    codec.model.eval()
    return codec


def load_f0(root: Path, codec_name: str, external: Mapping[str, str], *,
            device: str = "cuda", seed: int = SEED):
    from .config import f0_checkpoint

    path = f0_checkpoint(root, codec_name, seed)
    if not path.is_file():
        raise FileNotFoundError(f"missing formal F0 checkpoint: {path}")
    state, model, sigma = load_predictor(path, codec_name, device)
    model.requires_grad_(False)
    model.eval()
    return state, model, sigma, path


def snapshot_decoder_state(codec) -> dict[str, torch.Tensor]:
    # Keep the pristine D0 decoder snapshot on CPU to avoid duplicating large
    # decoder weights in GPU memory while D1/D2 or TT operators are evaluated.
    return {
        key: value.detach().cpu().clone()
        for key, value in codec.model.decoder.state_dict().items()
    }


def restore_decoder_state(codec, state: Mapping[str, torch.Tensor]) -> None:
    decoder = codec.model.decoder
    decoder.load_state_dict(state, strict=True)
    decoder.eval()
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)


def load_arm_decoder(codec, root: Path, arm: str, codec_name: str,
                     role: str | None = None, *, seed: int = SEED) -> int:
    from .config import decoder_checkpoint

    path = decoder_checkpoint(root, arm, codec_name, seed)
    if not path.is_file():
        raise FileNotFoundError(f"missing formal {arm} checkpoint: {path}")
    step = load_decoder(codec, path, codec_name, role or arm)
    codec.model.decoder.eval()
    for parameter in codec.model.decoder.parameters():
        parameter.requires_grad_(False)
    return step


def encode_pixels(pixels: np.ndarray, codec, *, encode_batch: int = 8,
                  frame_batch: int = 32, size: int = SIZE) -> torch.Tensor:
    return latent_of(pixels, codec, encode_batch, frame_batch, size)


def load_pixels(plan, *, stride: int = STRIDE, size: int = SIZE) -> np.ndarray:
    return load_group(plan, stride, size)


def write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(payload))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_locked(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Read and validate the K=10 locked hyperparameters from calibration."""
    path = calibration_path(root)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing calibration lock {path}; run calibration first")
    payload = read_json(path)
    locked = payload.get("locked")
    if not isinstance(locked, Mapping):
        raise RuntimeError(f"{path} has no locked hyperparameter table")
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for codec in CODECS:
        if codec not in locked:
            raise RuntimeError(f"{path}: missing codec {codec!r} in locked table")
        result[codec] = {}
        for method in ("tt_pixel", "tt_latent"):
            entry = locked[codec].get(method)
            if not isinstance(entry, Mapping):
                raise RuntimeError(
                    f"{path}: missing locked entry {codec}:{method}")
            lr = float(entry["lr"])
            steps = int(entry.get("steps", 10))
            if not lr > 0:
                raise RuntimeError(f"{path}: invalid lr {lr} for {codec}:{method}")
            if steps != 10:
                raise RuntimeError(
                    f"{path}: main budget must use K=10, got {steps} "
                    f"for {codec}:{method}")
            result[codec][method] = {
                **dict(entry),
                "lr": lr,
                "steps": steps,
                "micro_batch": int(entry["micro_batch"]),
            }
    return result


def micro_batch_for(codec_name: str, override: int = 0) -> int:
    from .config import DEFAULT_MICRO_BATCH

    if override and int(override) > 0:
        return int(override)
    return int(DEFAULT_MICRO_BATCH.get(codec_name, 8))


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "build_formal_plan",
    "clear_cuda",
    "encode_pixels",
    "load_arm_decoder",
    "load_codec",
    "load_f0",
    "load_locked",
    "load_pixels",
    "micro_batch_for",
    "read_json",
    "resolve_external",
    "restore_decoder_state",
    "snapshot_decoder_state",
    "write_json_file",
]
