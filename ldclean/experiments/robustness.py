"""Robustness and anti-shortcut checks for the a1 decoder.

The a1 decoder is compared with the codec's original G on validation clips
under pixel-interface perturbations (JPEG, Gaussian noise, blur) and latent
quantization.  Metrics are reported overall, by motion bin, and against the
copy baseline.  This is an evaluation-only runner: no weights are updated.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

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
from .common import (
    load_decoder,
    merge_params,
    reject_unknown,
    requirement_path,
    resolve_device,
)

DEFAULTS: dict[str, Any] = {
    "data": {
        "clips": 64,
        "offset": 0,
        "stride": 4,
        "size": 256,
        "eval_seed": 20261128,
        "include_entry": False,
    },
    "eval": {
        "batch": 16,
        "encode_batch": 8,
        "frame_batch": 32,
        "decode_chunk": 8,
        "device": "cuda",
        "jpeg_qualities": [90, 75, 50],
        "noise_sigmas": [0.01, 0.03, 0.05],
        "blur_kernels": [3, 5, 7],
        "quant_bits": [8, 6, 4],
    },
}


def params(ctx: RunnerContext) -> dict[str, Any]:
    merged = merge_params(DEFAULTS, ctx.params)
    reject_unknown("robustness", "data", merged["data"],
                   {"clips", "offset", "stride", "size", "eval_seed",
                    "include_entry"})
    reject_unknown("robustness", "eval", merged["eval"],
                   {"batch", "encode_batch", "frame_batch", "decode_chunk",
                    "device", "jpeg_qualities", "noise_sigmas",
                    "blur_kernels", "quant_bits"})
    data = merged["data"]
    evaluation = merged["eval"]
    if int(data["size"]) != 256:
        raise ExecutionError("robustness currently requires size == 256")
    if int(data["clips"]) <= 0:
        raise ExecutionError("robustness.data.clips must be positive")
    if int(data["offset"]) < 0:
        raise ExecutionError("robustness.data.offset must be >= 0")
    for key in ("batch", "encode_batch", "frame_batch", "decode_chunk"):
        if int(evaluation[key]) <= 0:
            raise ExecutionError(f"robustness.eval.{key} must be positive")
    for quality in evaluation["jpeg_qualities"]:
        if not 1 <= int(quality) <= 100:
            raise ExecutionError("jpeg_qualities must be in 1..100")
    for sigma in evaluation["noise_sigmas"]:
        if float(sigma) <= 0:
            raise ExecutionError("noise_sigmas must be positive")
    for kernel in evaluation["blur_kernels"]:
        if int(kernel) <= 0 or int(kernel) % 2 == 0:
            raise ExecutionError("blur_kernels must be positive odd numbers")
    for bits in evaluation["quant_bits"]:
        if not 2 <= int(bits) <= 16:
            raise ExecutionError("quant_bits must be in 2..16")
    return merged


def _output_path(ctx: RunnerContext) -> Path:
    for item in ctx.job.produces:
        if item.id == "robustness.metrics":
            return item.path
    raise ExecutionError("catalog does not declare robustness.metrics")


def _decode(codec, latents: torch.Tensor, chunk: int) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for piece in latents.split(chunk):
        out.append(codec.decode(piece).float().clamp(0.0, 1.0))
    return torch.cat(out)


def _encode(codec, images: torch.Tensor, chunk: int) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for piece in images.split(chunk):
        out.append(codec.encode(piece))
    return torch.cat(out)


def _pixel_stats(image: torch.Tensor,
                 truth: torch.Tensor) -> tuple[torch.Tensor, ...]:
    mse = (image - truth).pow(2).flatten(1).mean(1).clamp_min(1e-12)
    return (10.0 * torch.log10(1.0 / mse),
            (image - truth).abs().flatten(1).mean(1),
            mse)


def _relative_idem(codec, image: torch.Tensor, z: torch.Tensor,
                   chunk: int) -> torch.Tensor:
    again = _encode(codec, image, chunk)
    numerator = (again - z).flatten(1).pow(2).mean(1)
    denominator = z.flatten(1).pow(2).mean(1).clamp_min(1e-6)
    return numerator / denominator


def _edge_energy(image: torch.Tensor) -> torch.Tensor:
    dx = (image[..., :, 1:] - image[..., :, :-1]).abs()
    dy = (image[..., 1:, :] - image[..., :-1, :]).abs()
    return 0.5 * (dx.mean(dim=(1, 2, 3)) + dy.mean(dim=(1, 2, 3)))


def _record(codec, image: torch.Tensor, truth: torch.Tensor,
            z: torch.Tensor, encode_chunk: int) -> dict[str, list[float]]:
    psnr, l1, _ = _pixel_stats(image, truth)
    return {
        "psnr": psnr.cpu().tolist(),
        "l1": l1.cpu().tolist(),
        "idem": _relative_idem(codec, image, z, encode_chunk).cpu().tolist(),
        "edge": _edge_energy(image).cpu().tolist(),
    }


def _append(store: dict[str, list[float]],
            record: dict[str, list[float]]) -> None:
    for key, values in record.items():
        store.setdefault(key, []).extend(values)


def _jpeg(image: torch.Tensor, quality: int) -> torch.Tensor:
    frames = (image.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
              * 255.0).round().astype(np.uint8)
    out: list[np.ndarray] = []
    for frame in frames:
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise ExecutionError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ExecutionError("JPEG decoding failed")
        out.append(decoded)
    array = np.stack(out).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(0, 3, 1, 2).to(image.device)


def _gaussian_kernel(size: int, device: torch.device,
                     dtype: torch.dtype) -> torch.Tensor:
    sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    weights = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    weights = weights / weights.sum()
    kernel = (weights[:, None] * weights[None, :])
    return kernel.expand(3, 1, size, size).contiguous()


def _blur(image: torch.Tensor, size: int) -> torch.Tensor:
    kernel = _gaussian_kernel(size, image.device, image.dtype)
    pad = size // 2
    return F.conv2d(F.pad(image, (pad,) * 4, mode="reflect"), kernel,
                    groups=3)


def _quantize(z: torch.Tensor, bits: int) -> torch.Tensor:
    low = z.amin(dim=(2, 3), keepdim=True)
    high = z.amax(dim=(2, 3), keepdim=True)
    step = (high - low).clamp_min(1e-6) / (2 ** int(bits) - 1)
    return torch.round((z - low) / step) * step + low


def _latent_error(quantized: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    numerator = (quantized - z).flatten(1).pow(2).mean(1)
    denominator = z.flatten(1).pow(2).mean(1).clamp_min(1e-6)
    return numerator / denominator


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "median": None, "n": 0}
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "n": len(array),
    }


def _summarize(rows: dict[str, list[float]]) -> dict[str, Any]:
    return {key: _summary(values) for key, values in rows.items()}


def _motion_bins(motion: list[float]) -> tuple[list[float], list[str]]:
    if not motion:
        return [], []
    array = np.asarray(motion, dtype=float)
    low, high = np.quantile(array, [1 / 3, 2 / 3])
    labels: list[str] = []
    for value in array:
        if value <= low:
            labels.append("low")
        elif value <= high:
            labels.append("mid")
        else:
            labels.append("high")
    return array.tolist(), labels


def _bin_summary(rows: dict[str, list[float]], labels: list[str],
                 motion: list[float]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("low", "mid", "high"):
        selected = [index for index, label in enumerate(labels)
                    if label == name]
        entry: dict[str, Any] = {
            "n": len(selected),
            "motion_mean": (float(np.mean([motion[index]
                                           for index in selected]))
                            if selected else None),
        }
        for key, values in rows.items():
            entry[key] = _summary([values[index] for index in selected])
        result[name] = entry
    return result


def _run_arm(codec, z: torch.Tensor, truth: torch.Tensor, *,
             encode_chunk: int, decode_chunk: int, batch: int,
             perturbation: dict[str, Any] | None,
             seed: int) -> tuple[
                 dict[str, list[float]], dict[str, Any],
                 list[float]]:
    rows: dict[str, list[float]] = {
        "psnr": [], "l1": [], "idem": [], "edge": []}
    perturbation_rows: dict[str, Any] = {}
    if perturbation is not None:
        for family in ("jpeg", "noise", "blur", "quant"):
            perturbation_rows[family] = {}
            for value in perturbation[family]:
                perturbation_rows[family][value] = {
                    "psnr": [], "l1": [], "idem": [], "change": []}
    latent_error: list[float] = []
    for start in range(0, len(z), batch):
        stop = min(len(z), start + batch)
        z_chunk = z[start:stop].to(codec.device).float()
        truth_chunk = truth[start:stop].to(codec.device).float()
        image = _decode(codec, z_chunk, decode_chunk)
        _append(rows, _record(codec, image, truth_chunk, z_chunk,
                              encode_chunk))

        if perturbation is None:
            del image, z_chunk, truth_chunk
            continue

        for quality in perturbation["jpeg"]:
            changed = _jpeg(image, int(quality))
            psnr, l1, _ = _pixel_stats(changed, truth_chunk)
            _append(perturbation_rows["jpeg"][quality], {
                "psnr": psnr.cpu().tolist(),
                "l1": l1.cpu().tolist(),
                "idem": _relative_idem(
                    codec, changed, z_chunk, encode_chunk).cpu().tolist(),
                "change": (changed - image).abs().flatten(1).mean(1)
                .cpu().tolist(),
            })
            del changed

        generator = torch.Generator(device=image.device)
        generator.manual_seed(int(seed) + start)
        for sigma in perturbation["noise"]:
            noise = torch.randn(image.shape, generator=generator,
                                device=image.device, dtype=image.dtype)
            changed = (image + float(sigma) * noise).clamp(0.0, 1.0)
            psnr, l1, _ = _pixel_stats(changed, truth_chunk)
            _append(perturbation_rows["noise"][sigma], {
                "psnr": psnr.cpu().tolist(),
                "l1": l1.cpu().tolist(),
                "idem": _relative_idem(
                    codec, changed, z_chunk, encode_chunk).cpu().tolist(),
                "change": (changed - image).abs().flatten(1).mean(1)
                .cpu().tolist(),
            })
            del changed, noise

        for kernel in perturbation["blur"]:
            changed = _blur(image, int(kernel))
            psnr, l1, _ = _pixel_stats(changed, truth_chunk)
            _append(perturbation_rows["blur"][kernel], {
                "psnr": psnr.cpu().tolist(),
                "l1": l1.cpu().tolist(),
                "idem": _relative_idem(
                    codec, changed, z_chunk, encode_chunk).cpu().tolist(),
                "change": (changed - image).abs().flatten(1).mean(1)
                .cpu().tolist(),
            })
            del changed

        for bits in perturbation["quant"]:
            quantized = _quantize(z_chunk, int(bits))
            changed = _decode(codec, quantized, decode_chunk)
            psnr, l1, _ = _pixel_stats(changed, truth_chunk)
            quant_error = _latent_error(quantized, z_chunk)
            _append(perturbation_rows["quant"][bits], {
                "psnr": psnr.cpu().tolist(),
                "l1": l1.cpu().tolist(),
                "idem": _relative_idem(
                    codec, changed, quantized, encode_chunk).cpu().tolist(),
                "change": quant_error.cpu().tolist(),
            })
            latent_error.extend(quant_error.cpu().tolist())
            del quantized, changed

        del image, z_chunk, truth_chunk
    return rows, perturbation_rows, latent_error


def _perturbation_summary(rows: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for family, by_value in rows.items():
        result[family] = {
            str(value): _summarize(values)
            for value, values in by_value.items()
        }
    return result


def run(ctx: RunnerContext) -> dict[str, Any]:
    merged = params(ctx)
    data = merged["data"]
    evaluation = merged["eval"]
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("robustness requires a codec selector")
    seed = ctx.job.seed
    if seed is None:
        raise ExecutionError("robustness requires a seed selector")
    checkpoint = requirement_path(ctx, "decoder.idem.final")
    output = _output_path(ctx)

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data["stride"])
    size = int(data["size"])
    device = resolve_device("robustness", evaluation)
    started = time.time()
    cv2.setNumThreads(1)
    try:
        total = int(data["offset"]) + int(data["clips"])
        plan = make_filtered_plan(
            total, "validation", int(data["eval_seed"]),
            stride, root)[int(data["offset"]):]
        valid = entry_valid_mask(
            plan, include_entry=bool(data["include_entry"]))
        print(f"robustness {codec_name} seed {seed}: {len(plan)} clips, "
              f"{int((~valid).sum())} supervision positions masked", flush=True)
        pixels = load_group(plan, stride, size)
        real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).float()
                / 255.0)
        codec = build_codec(codec_name, ctx.config.external, device=device,
                            resolution=size)
        latents = latent_of(pixels, codec,
                            int(evaluation["encode_batch"]),
                            int(evaluation["frame_batch"]), size)
        del pixels
        truth = real[:, 3:8].reshape(-1, 3, size, size)
        source = real[:, 2:7].reshape(-1, 3, size, size)
        z = latents[:, 3:8].reshape(
            -1, codec.channels, codec.hw, codec.hw)
        motion = (truth - source).abs().mean(dim=(1, 2, 3))
        copy_psnr, copy_l1, _ = _pixel_stats(source, truth)
        copy = {
            "psnr": _summary(copy_psnr.cpu().tolist()),
            "l1": _summary(copy_l1.cpu().tolist()),
        }
        del real, latents, source
        torch.cuda.empty_cache()

        original_state = {
            key: value.detach().cpu().clone()
            for key, value in codec.model.decoder.state_dict().items()
        }
        a1_step = load_decoder(codec, checkpoint, codec_name, "a1")
        perturbation = {
            "jpeg": [int(value) for value in evaluation["jpeg_qualities"]],
            "noise": [float(value) for value in evaluation["noise_sigmas"]],
            "blur": [int(value) for value in evaluation["blur_kernels"]],
            "quant": [int(value) for value in evaluation["quant_bits"]],
        }
        a1_rows, a1_perturbed, a1_latent_error = _run_arm(
            codec, z, truth, encode_chunk=int(evaluation["encode_batch"]),
            decode_chunk=int(evaluation["decode_chunk"]),
            batch=int(evaluation["batch"]), perturbation=perturbation,
            seed=int(seed))
        print(f"  a1 arm {len(a1_rows['psnr'])} frames  "
              f"{time.time() - started:.0f}s", flush=True)

        codec.model.decoder.load_state_dict(original_state, strict=True)
        codec.model.decoder.eval()
        original_rows, _, _ = _run_arm(
            codec, z, truth, encode_chunk=int(evaluation["encode_batch"]),
            decode_chunk=int(evaluation["decode_chunk"]),
            batch=int(evaluation["batch"]), perturbation=None,
            seed=int(seed))
        print(f"  original arm {len(original_rows['psnr'])} frames  "
              f"{time.time() - started:.0f}s", flush=True)

        motion_values, labels = _motion_bins(motion.cpu().tolist())
        a1_summary = _summarize(a1_rows)
        original_summary = _summarize(original_rows)
        perturbation_summary = _perturbation_summary(a1_perturbed)
        perturbation_delta = {}
        for family, by_value in perturbation_summary.items():
            perturbation_delta[family] = {}
            for value, entry in by_value.items():
                perturbation_delta[family][value] = {
                    f"{key}_delta": (
                        entry[key]["mean"] - a1_summary[key]["mean"]
                        if entry[key]["mean"] is not None
                        and a1_summary[key]["mean"] is not None else None)
                    for key in ("psnr", "l1", "idem")
                }

        edge_truth = float(_edge_energy(truth).mean())
        edge_scale = max(edge_truth, 1e-6)
        anti_shortcut = {
            "copy": copy,
            "a1_psnr": a1_summary["psnr"],
            "original_psnr": original_summary["psnr"],
            "psnr_gain_a1_vs_original": (
                a1_summary["psnr"]["mean"]
                - original_summary["psnr"]["mean"]),
            "a1_idem": a1_summary["idem"],
            "original_idem": original_summary["idem"],
            "idem_delta_a1_vs_original": (
                a1_summary["idem"]["mean"]
                - original_summary["idem"]["mean"]),
            "edge_ratio_a1_vs_truth": (
                a1_summary["edge"]["mean"] / edge_scale),
            "edge_ratio_original_vs_truth": (
                original_summary["edge"]["mean"] / edge_scale),
        }
        metrics = {
            "schema_version": 1,
            "experiment": "robustness",
            "job": ctx.job.key,
            "codec": codec_name,
            "seed": int(seed),
            "checkpoint": str(checkpoint),
            "checkpoint_step": a1_step,
            "data": {
                "clips": len(plan),
                "videos": len({spec.scene for spec in plan}),
                "positions": 5,
                "plan_sha256": plan_digest(plan),
                "entry_masked": int((~valid).sum()),
                "stride": stride,
                "size": size,
            },
            "summary": {
                "a1": a1_summary,
                "original": original_summary,
            },
            "perturbations": {
                "summary": perturbation_summary,
                "delta_vs_clean_a1": perturbation_delta,
                "latent_error": _summary(a1_latent_error),
            },
            "motion": {
                "bins": _bin_summary(a1_rows, labels, motion_values),
                "original_bins": _bin_summary(
                    original_rows, labels, motion_values),
            },
            "anti_shortcut": anti_shortcut,
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(output, metrics)
        print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
        return {
            "a1_psnr": a1_summary["psnr"]["mean"],
            "psnr_gain": anti_shortcut["psnr_gain_a1_vs_original"],
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["params", "run"]
