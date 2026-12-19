"""Shared implementation of the five-step free-rollout experiments.

``rollout_latent`` writes F's prediction directly into the history.
``rollout_pixel`` decodes it, re-encodes the image and writes that latent
back.  Both start from the three real history frames and score positions
t=3..7 against the real clip.  No frames are written to disk.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import cv2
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
from ..eval.rollout import (
    FEEDBACK_KEYS,
    ROW_KEYS,
    ROW_META,
    accumulate_rows,
    latent_rollout,
    pixel_rollout,
    summarize,
)
from ..models.predictor import SUPERVISE_START
from ..runner import RunnerContext
from ..training.latents import latent_of
from ..util import write_json
from .common import (
    decode_latents,
    load_predictor,
    merge_params,
    reject_unknown,
    requirement_path,
    resolve_device,
)

FEEDBACK = {
    "rollout_latent": ("latent", "rollout.latent.metrics"),
    "rollout_pixel": ("pixel", "rollout.pixel.metrics"),
}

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
        "batch": 32,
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


def params(ctx: RunnerContext, experiment: str) -> dict[str, Any]:
    merged = merge_params(DEFAULTS, ctx.params)
    reject_unknown(experiment, "data", merged["data"],
                   {"stride", "size", "eval_seed", "clips", "offset",
                    "include_entry"})
    reject_unknown(experiment, "eval", merged["eval"],
                   {"batch", "encode_batch", "frame_batch", "decode_chunk",
                    "device", "radius", "margin", "threshold", "min_area",
                    "bootstrap_draws", "bootstrap_seed"})
    data = merged["data"]
    evaluation = merged["eval"]
    if int(data["size"]) != 256:
        raise ExecutionError(f"{experiment} currently requires size == 256")
    if int(data["clips"]) <= 0:
        raise ExecutionError(f"{experiment}.data.clips must be positive")
    if int(data["offset"]) < 0:
        raise ExecutionError(f"{experiment}.data.offset must be >= 0")
    for key in ("batch", "encode_batch", "decode_chunk"):
        if int(evaluation[key]) <= 0:
            raise ExecutionError(f"{experiment}.eval.{key} must be positive")
    if int(evaluation["bootstrap_draws"]) < 0:
        raise ExecutionError("bootstrap_draws must be >= 0")
    return merged


def _output_path(ctx: RunnerContext, artifact_id: str) -> Path:
    for item in ctx.job.produces:
        if item.id == artifact_id:
            return item.path
    raise ExecutionError(f"catalog does not declare {artifact_id}")


def initial_history(latents: torch.Tensor) -> torch.Tensor:
    """The three real frames that seed a free rollout.

    The predictor is autoregressive in frames; feeding it the seven
    teacher-forced frames would make the first prediction frame 8 instead of
    frame 3 and shift every scored position.
    """
    return latents[:, :SUPERVISE_START]


def run(ctx: RunnerContext, experiment: str) -> dict[str, Any]:
    if experiment not in FEEDBACK:
        raise ExecutionError(f"unknown rollout experiment {experiment!r}")
    mode, artifact_id = FEEDBACK[experiment]
    params_ = params(ctx, experiment)
    data_params = params_["data"]
    eval_params = params_["eval"]
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError(f"{experiment} requires a codec selector")
    seed = ctx.job.seed
    if seed is None:
        raise ExecutionError(f"{experiment} requires a seed selector")
    checkpoint = requirement_path(ctx, "f_nmse.final")
    output = _output_path(ctx, artifact_id)

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data_params["stride"])
    size = int(data_params["size"])
    device = resolve_device(experiment, eval_params)
    started = time.time()
    cv2.setNumThreads(1)
    try:
        state, model, sigma = load_predictor(checkpoint, codec_name, device)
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
        valid = entry_valid_mask(
            plan, include_entry=bool(data_params["include_entry"]))
        print(f"{experiment} {codec_name} seed {seed}: {len(plan)} clips, "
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

        batch = int(eval_params["batch"])
        clips = len(plan)
        scenes = [spec.scene for spec in plan]
        frames = torch.empty(
            (clips, POSITIONS, 3, size, size), dtype=torch.float16)
        rows: dict[str, list[Any]] = {
            key: [] for key in ROW_META + ROW_KEYS
            + (FEEDBACK_KEYS if mode == "pixel" else ())
        }
        for start in range(0, clips, batch):
            stop = min(clips, start + batch)
            history = initial_history(latents[start:stop]).to(device)
            if mode == "pixel":
                preds, decoded, feedback = pixel_rollout(
                    model, codec, history, POSITIONS,
                    decode_chunk=int(eval_params["decode_chunk"]),
                    encode_chunk=int(eval_params["encode_batch"]))
                frames[start:stop] = decoded
            else:
                preds = latent_rollout(model, history, POSITIONS)
                feedback = None
                frames[start:stop] = decode_latents(
                    codec, preds,
                    decode_chunk=int(eval_params["decode_chunk"]),
                    positions=POSITIONS).half()
            accumulate_rows(
                rows, preds=preds, feedback=feedback, frames=frames[start:stop],
                latents=latents[start:stop], real=real[start:stop],
                valid=valid[start:stop], videos=scenes[start:stop],
                sigma=sigma)
            print(f"  rollout {stop}/{clips}  "
                  f"{time.time() - started:.0f}s", flush=True)

        summary = summarize(
            rows, POSITIONS, draws=int(eval_params["bootstrap_draws"]),
            seed=int(eval_params["bootstrap_seed"]))
        kinematics = position_kinematics(
            frames, real, scenes, eval_params, device)
        for p in range(POSITIONS):
            summary["steps"][str(p)].update(kinematics[str(p)])

        metrics = {
            "schema_version": 1,
            "experiment": experiment,
            "feedback": mode,
            "job": ctx.job.key,
            "codec": codec_name,
            "seed": int(seed),
            "checkpoint": str(checkpoint),
            "checkpoint_step": int(state.get("step", 0)),
            "data": {
                "clips": clips,
                "videos": len(set(scenes)),
                "positions": POSITIONS,
                "plan_sha256": plan_digest(plan),
                "entry_masked": int((~valid).sum()),
                "stride": stride,
            },
            "summary": summary,
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(output, metrics)
        print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
        overall = summary["overall"]
        return {
            "nmse": (overall.get("nmse") or {}).get("value"),
            "pixel_psnr": (overall.get("psnr") or {}).get("value"),
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["FEEDBACK", "initial_history", "run"]
