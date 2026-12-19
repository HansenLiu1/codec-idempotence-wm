"""Gradient geometry of the E-Q-G round-trip objective (C2).

For each valid position the probe starts at the previous real latent
``E(x_{t-1})`` and asks whether the descent direction of the pixel-interface
round-trip loss points towards the next real latent ``E(x_t)``.  The round-trip
reference is ``E(G(E(x_t)))`` by default, so the target latent itself has zero
loss.

The full gradient chain is ``G -> clamp -> E -> G -> decoder features``.  Two
straight-through controls skip the pixels or only the second decoder, and a
finite-step descent checks the loss change along each normalized direction.
No frames are written to disk.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..errors import ExecutionError
from ..eval.probe import (
    cosine,
    finite_descent,
    gradient_variants,
    reencode,
    stats,
)
from ..runner import RunnerContext
from ..util import write_json
from .probe_common import params, prepare, valid_positions

EXPERIMENT = "probe_roundtrip"
PROBE_DEFAULTS: dict[str, Any] = {
    "reference": "roundtrip",
    "steps": [2.0, 8.0, 32.0],
}


def _output_path(ctx: RunnerContext) -> Path:
    for item in ctx.job.produces:
        if item.id == "probe.roundtrip.metrics":
            return item.path
    raise ExecutionError("catalog does not declare probe.roundtrip.metrics")


def _validate(probe: dict[str, Any]) -> None:
    if probe["reference"] not in ("roundtrip", "data"):
        raise ExecutionError(
            "probe_roundtrip.probe.reference must be 'roundtrip' or 'data'")
    steps = [float(value) for value in probe["steps"]]
    if not steps or any(value <= 0 for value in steps):
        raise ExecutionError(
            "probe_roundtrip.probe.steps must be positive and nonempty")


def run(ctx: RunnerContext) -> dict[str, Any]:
    merged, probe, common = params(
        ctx, EXPERIMENT, "probe", PROBE_DEFAULTS,
        {"reference", "steps"})
    _validate(probe)
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("probe_roundtrip requires a codec selector")
    output = _output_path(ctx)
    reference_mode = str(probe["reference"])
    steps = tuple(float(value) for value in probe["steps"])
    quantize_pixels = bool(common["quantize"])
    started = time.time()
    cv2.setNumThreads(1)

    prepared = prepare(ctx, merged["data"], common)
    codec = prepared.codec
    distance = prepared.distance
    latents = prepared.latents
    valid = prepared.valid
    device = prepared.device
    sigma = prepared.sigma
    positions = valid_positions(valid)
    if not positions:
        raise ExecutionError("probe_roundtrip has no valid positions")
    weight = sigma.to(device).pow(-2).view(1, -1, 1, 1)
    rng = torch.Generator(device=device).manual_seed(0)

    with torch.no_grad():
        frame = prepared.real[0, 0].to(device)[None]
        checks = {
            "encode_grad_vs_encode_max_abs": float(
                (codec.encode_grad(frame) - codec.encode(frame)).abs().max()),
            "decoder_layers": len(codec.model.decoder.decoder_layers),
        }
        del frame

    rows: dict[str, list[dict[str, Any]]] = {"data": [], "copy": []}
    reference_shift: list[float] = []
    print(f"probe_roundtrip {codec_name}: {len(positions)} positions, "
          f"reference={reference_mode}, quantize={quantize_pixels}",
          flush=True)

    for index, (b, p) in enumerate(positions):
        t = 3 + p
        goal = latents[b, t].to(device)[None]
        if reference_mode == "roundtrip":
            ref_latent, _ = reencode(codec, goal, quantize_pixels)
        else:
            ref_latent = goal
        with torch.no_grad():
            ref_features = distance.capture(ref_latent)
        reference_shift.append(float((ref_latent - goal).norm()))

        for name, source in (("data", latents[b, t]),
                             ("copy", latents[b, t - 1])):
            point = source.to(device)[None]
            reencoded, clamped = reencode(codec, point, quantize_pixels)
            with torch.no_grad():
                reencoded_features = distance.capture(reencoded)
                direct = float(distance(distance.capture(point),
                                        ref_features))
            value = float(distance(reencoded_features, ref_features))
            grads = gradient_variants(
                codec, distance, point, ref_features, reencoded,
                reencoded_features, quantize_pixels)
            to_goal = goal - point
            row: dict[str, Any] = {
                "clip": int(b),
                "position": int(p),
                "loss": value,
                "loss_direct": direct,
                "clamp_fraction": clamped,
                "eps": float((reencoded - point).norm()),
                "dist_to_target": float(to_goal.norm()),
            }
            directions: dict[str, torch.Tensor] = {}
            for variant, (forward, grad) in grads.items():
                row[f"forward_gap_{variant}"] = abs(forward - value)
                row[f"grad_norm_{variant}"] = float(grad.norm())
                if variant != "true":
                    row[f"cos_true_{variant}"] = cosine(
                        grads["true"][1], grad)
                if name != "data":
                    row[f"cos_target_{variant}"] = cosine(-grad, to_goal)
                directions[variant] = -grad / grad.norm().clamp_min(1e-12)
            if name != "data":
                directions["to_target"] = to_goal / to_goal.norm().clamp_min(
                    1e-12)
                nmse = to_goal * weight
                row["cos_target_nmse"] = cosine(nmse, to_goal)
                directions["nmse"] = nmse / nmse.norm().clamp_min(1e-12)
            noise = torch.randn(point.shape, generator=rng, device=device)
            directions["random"] = noise / noise.norm().clamp_min(1e-12)
            for direction, unit in directions.items():
                changes = finite_descent(
                    codec, distance, point, ref_features, unit, steps,
                    quantize_pixels, base=value)
                for size, change in changes.items():
                    row[f"descent_{direction}_{size:g}"] = change
            rows[name].append(row)
            del grads, directions
        if (index + 1) % 10 == 0 or index + 1 == len(positions):
            print(f"  {index + 1}/{len(positions)}  "
                  f"{time.time() - started:.0f}s", flush=True)

    summary: dict[str, Any] = {}
    for name, items in rows.items():
        keys = [key for key in items[0] if key not in ("clip", "position")]
        summary[name] = {
            key: stats([item.get(key, np.nan) for item in items])
            for key in keys
        }
        for key in keys:
            if key.startswith("descent_"):
                values = np.asarray([item[key] for item in items], dtype=float)
                summary[name][key]["fraction_negative"] = float(
                    (values < 0).mean())

    metrics = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "job": ctx.job.key,
        "codec": codec_name,
        "reference": reference_mode,
        "quantize": quantize_pixels,
        "data": {
            "clips": len(prepared.plan),
            "videos": len(set(prepared.scenes)),
            "positions": len(positions),
            "stride": int(merged["data"]["stride"]),
            "entry_masked": int((~valid).sum()),
        },
        "checks": checks,
        "reference_shift": stats(reference_shift),
        "sigma_source": "probe clips",
        "summary": summary,
        "rows": rows,
        "elapsed_s": round(time.time() - started, 1),
    }
    write_json(output, metrics)
    print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
    copy = summary["copy"]
    return {
        "cos_target_true": copy["cos_target_true"].get("median"),
        "cos_target_nmse": copy["cos_target_nmse"].get("median"),
        "loss": copy["loss"].get("median"),
        "elapsed_s": metrics["elapsed_s"],
    }


__all__ = ["EXPERIMENT", "run"]
