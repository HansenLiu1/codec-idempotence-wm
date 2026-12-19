"""Direct latent optimization against the round-trip objective (C2).

Start from the previous real latent ``E(x_{t-1})`` and optimize it with Adam
for a fixed number of steps.  The default objective is the same decoder-feature
round trip used by ``probe_roundtrip``; a ``pixel`` objective is kept as a
control.  Every step records pixel error, latent NMSE to ``E(x_t)`` and the
re-encode drift ``E(G(z)) - z``.  No frames are written to disk.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..errors import ExecutionError
from ..eval.kinematics import median_ci
from ..eval.probe import (
    StraightThrough,
    quantize,
    reencode,
    roundtrip_loss,
)
from ..runner import RunnerContext
from ..util import write_json
from .probe_common import params, prepare, valid_positions

EXPERIMENT = "probe_optimize"
OPTIMIZE_DEFAULTS: dict[str, Any] = {
    "objective": "pixel",
    "steps": 50,
    "lr": 0.01,
    "chunk": 8,
}


def _output_path(ctx: RunnerContext) -> Path:
    for item in ctx.job.produces:
        if item.id == "probe.optimize.metrics":
            return item.path
    raise ExecutionError("catalog does not declare probe.optimize.metrics")


def _validate(optimize: dict[str, Any]) -> None:
    if optimize["objective"] not in ("roundtrip", "pixel"):
        raise ExecutionError(
            "probe_optimize.optimize.objective must be 'roundtrip' or 'pixel'")
    if int(optimize["steps"]) <= 0:
        raise ExecutionError("probe_optimize.optimize.steps must be positive")
    if float(optimize["lr"]) <= 0:
        raise ExecutionError("probe_optimize.optimize.lr must be positive")
    if int(optimize["chunk"]) <= 0:
        raise ExecutionError("probe_optimize.optimize.chunk must be positive")


@torch.no_grad()
def _per_sample(frame: torch.Tensor, again: torch.Tensor, z: torch.Tensor,
                goal: torch.Tensor, target: torch.Tensor,
                sigma: torch.Tensor) -> dict[str, np.ndarray]:
    scale = sigma.view(1, -1, 1, 1)
    pixel = (frame - target).pow(2).flatten(1).mean(1)
    latent_mse = (z - goal).pow(2).flatten(1).mean(1)
    latent_nmse = ((z - goal) / scale).pow(2).flatten(1).mean(1)
    drift = (again - z).pow(2).flatten(1).mean(1)
    return {
        "pixel_mse": pixel.cpu().numpy(),
        "pixel_psnr": (10.0 * torch.log10(
            1.0 / pixel.clamp_min(1e-12))).cpu().numpy(),
        "latent_mse": latent_mse.cpu().numpy(),
        "latent_nmse": latent_nmse.cpu().numpy(),
        "drift_mse": drift.cpu().numpy(),
    }


def run(ctx: RunnerContext) -> dict[str, Any]:
    merged, optimize, common = params(
        ctx, EXPERIMENT, "optimize", OPTIMIZE_DEFAULTS,
        {"objective", "steps", "lr", "chunk"})
    _validate(optimize)
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("probe_optimize requires a codec selector")
    output = _output_path(ctx)
    objective = str(optimize["objective"])
    steps = int(optimize["steps"])
    lr = float(optimize["lr"])
    chunk = int(optimize["chunk"])
    quantize_pixels = bool(common["quantize"])
    draws = int(common["bootstrap_draws"])
    bootstrap_seed = int(common["bootstrap_seed"])
    started = time.time()
    cv2.setNumThreads(1)

    prepared = prepare(ctx, merged["data"], common)
    codec = prepared.codec
    distance = prepared.distance
    latents = prepared.latents
    real = prepared.real
    valid = prepared.valid
    device = prepared.device
    sigma = prepared.sigma.to(device)
    positions = valid_positions(valid)
    if not positions:
        raise ExecutionError("probe_optimize has no valid positions")
    print(f"probe_optimize {codec_name}: {len(positions)} positions, "
          f"objective={objective}, steps={steps}, lr={lr}", flush=True)

    rows: list[dict[str, Any]] = []
    curve: dict[int, dict[str, list[float]]] = {}
    rt_initial_sum = 0.0
    rt_final_sum = 0.0
    total = 0
    metadata = {
        "steps": steps,
        "lr": lr,
        "objective": objective,
        "quantize": quantize_pixels,
    }
    for start in range(0, len(positions), chunk):
        batch = positions[start:start + chunk]
        index = np.asarray([item[0] for item in batch], dtype=int)
        pos = np.asarray([item[1] for item in batch], dtype=int)
        t = 3 + pos
        goal = latents[index, t].to(device)
        copy = latents[index, t - 1].to(device)
        target = real[index, t].to(device)
        videos = [prepared.scenes[row] for row in index]
        with torch.no_grad():
            ref_latent, _ = reencode(codec, goal, quantize_pixels)
            ref_features = distance.capture(ref_latent)
            frame = codec.decode(copy).clamp(0.0, 1.0)
            if quantize_pixels:
                frame = quantize(frame)
            again = codec.encode(frame)
            initial = _per_sample(
                frame, again, copy, goal, target, sigma)
            rt_initial = roundtrip_loss(
                codec, distance, copy, ref_features, quantize_pixels)

        z = copy.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=lr)
        for step in range(steps + 1):
            frame = codec.decode(z).clamp(0.0, 1.0)
            if quantize_pixels:
                frame = StraightThrough.apply(frame, quantize(frame.detach()))
            if objective == "roundtrip":
                again = codec.encode_grad(frame)
                features = distance.capture(again)
                loss = distance(features, ref_features)
            else:
                again = codec.encode(frame)
                loss = (frame - target).pow(2).mean()
            with torch.no_grad():
                values = _per_sample(
                    frame.detach(), again.detach(), z.detach(), goal,
                    target, sigma)
            entry = curve.setdefault(step, {})
            entry.setdefault("loss", []).append(float(loss.detach()))
            for key, value in values.items():
                entry.setdefault(key, []).append(float(value.mean()))
            if step == steps:
                final = values
                rt_final = roundtrip_loss(
                    codec, distance, z.detach(), ref_features,
                    quantize_pixels)
            else:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        for offset, (b, p) in enumerate(batch):
            rows.append({
                "clip": int(b),
                "position": int(p),
                "video": int(videos[offset]),
                **{f"{key}_initial": float(initial[key][offset])
                   for key in initial},
                **{f"{key}_final": float(final[key][offset])
                   for key in final},
            })
        rt_initial_sum += rt_initial * len(batch)
        rt_final_sum += rt_final * len(batch)
        total += len(batch)
        print(f"  {min(start + chunk, len(positions))}/{len(positions)}  "
              f"{time.time() - started:.0f}s", flush=True)

    values = {
        key: np.asarray([row[f"{key}_final"] - row[f"{key}_initial"]
                         for row in rows], dtype=float)
        for key in ("pixel_mse", "latent_mse", "latent_nmse", "drift_mse")
    }
    videos = np.asarray([row["video"] for row in rows], dtype=int)
    mask = np.ones(len(rows), dtype=bool)

    def change(key: str) -> dict[str, object]:
        return median_ci(values[key], mask, videos, draws=draws,
                         seed=bootstrap_seed)

    summary = {
        "initial": {
            key: median_ci([row[f"{key}_initial"] for row in rows], mask,
                           videos, draws=draws, seed=bootstrap_seed)
            for key in values
        },
        "final": {
            key: median_ci([row[f"{key}_final"] for row in rows], mask,
                           videos, draws=draws, seed=bootstrap_seed)
            for key in values
        },
        "delta": {key: change(key) for key in values},
        "rt_loss_initial": rt_initial_sum / max(total, 1),
        "rt_loss_final": rt_final_sum / max(total, 1),
        "pixel_improved_fraction": float((values["pixel_mse"] < 0).mean()),
        "latent_worsened_fraction": float(
            (values["latent_nmse"] > 0).mean()),
        "both_fraction": float(
            ((values["pixel_mse"] < 0) & (values["latent_nmse"] > 0)).mean()),
    }
    metrics = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "job": ctx.job.key,
        "codec": codec_name,
        "objective": objective,
        "quantize": quantize_pixels,
        "options": metadata,
        "data": {
            "clips": len(prepared.plan),
            "videos": len(set(prepared.scenes)),
            "positions": len(positions),
            "stride": int(merged["data"]["stride"]),
            "entry_masked": int((~valid).sum()),
        },
        "summary": summary,
        "curve": [
            {"step": step,
             **{key: float(np.mean(values))
                for key, values in sorted(step_values.items())}}
            for step, step_values in sorted(curve.items())
        ],
        "rows": rows,
        "elapsed_s": round(time.time() - started, 1),
    }
    write_json(output, metrics)
    print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
    return {
        "pixel_improved_fraction": summary["pixel_improved_fraction"],
        "latent_worsened_fraction": summary["latent_worsened_fraction"],
        "delta_pixel_mse": summary["delta"]["pixel_mse"].get("value"),
        "delta_latent_nmse": summary["delta"]["latent_nmse"].get("value"),
        "elapsed_s": metrics["elapsed_s"],
    }


__all__ = ["EXPERIMENT", "run"]
