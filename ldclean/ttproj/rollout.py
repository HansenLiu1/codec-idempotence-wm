"""Step 3: same-model 5-step pixel-feedback rollouts with TT operators."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..data.clevrer import POSITIONS, load_group, plan_digest
from ..eval.kinematics import median_ci, position_kinematics
from ..eval.rollout import FEEDBACK_KEYS, ROW_KEYS, ROW_META
from ..models.predictor import CONTEXT_FRAMES, SUPERVISE_START
from ..training.latents import latent_of
from .common import (
    build_formal_plan,
    clear_cuda,
    load_codec,
    load_f0,
    load_locked,
    resolve_external,
    write_json_file,
)
from .config import (
    ALPHA,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CODECS,
    K_MAIN,
    METHODS,
    SEED,
    SIZE,
    STRIDE,
    rollout_metrics_path,
)
from .projection import project

TT_ROW_KEYS = tuple(ROW_KEYS) + ("mse_copy_ratio", "projection_residual")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float((a * b).sum() / (na * nb))


def _ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a.norm() / b.norm().clamp_min(1e-8))


def tt_pixel_rollout(model, codec, history: torch.Tensor, steps: int, *,
                     method: str, lr: float, proj_steps: int,
                     micro_batch: int) -> tuple[torch.Tensor, ...]:
    """Pixel-feedback rollout replacing G with a TT projection operator.

    Returns ``(preds, frames, feedbacks, residuals)`` on CPU with shapes
    ``[B,P,C,h,w]``, ``[B,P,3,H,W]`` (float16), ``[B,P,C,h,w]`` and
    ``[B,P]``.  ``history`` is ``[B,3,C,h,w]`` on the codec device.
    """
    preds: list[torch.Tensor] = []
    frames: list[torch.Tensor] = []
    feedbacks: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    for _ in range(int(steps)):
        with torch.no_grad():
            pred = model(history).detach().float()
        out = project(
            codec, pred, method, lr=float(lr), steps=int(proj_steps),
            micro_batch=int(micro_batch), diagnostics=False)
        frames_step = out.frames.detach()
        feedback_step = out.feedback.detach().float()
        residual_step = out.residual.detach().float()
        preds.append(pred.cpu())
        frames.append(frames_step.cpu().half())
        feedbacks.append(feedback_step.cpu())
        residuals.append(residual_step.cpu())
        history = torch.cat([history, feedback_step[:, None]], dim=1)[
            :, -CONTEXT_FRAMES:]
    return (
        torch.stack(preds, dim=1),
        torch.stack(frames, dim=1),
        torch.stack(feedbacks, dim=1),
        torch.stack(residuals, dim=1),
    )


def accumulate_tt_rows(rows: dict[str, list[Any]], *, preds: torch.Tensor,
                       feedback: torch.Tensor, residual: torch.Tensor,
                       frames: torch.Tensor, latents: torch.Tensor,
                       real: torch.Tensor, valid: np.ndarray,
                       videos: Sequence[int], sigma: torch.Tensor) -> None:
    """Append per-clip/per-position rows with the existing CLEVRER keys."""
    batch, positions = preds.shape[:2]
    target_latents = latents[:batch,
                             SUPERVISE_START:SUPERVISE_START + positions]
    source_latents = latents[:batch,
                             SUPERVISE_START - 1:SUPERVISE_START - 1 + positions]
    target_frames = real[:batch, SUPERVISE_START:SUPERVISE_START + positions]
    scale = sigma.view(-1, 1, 1)
    for b in range(batch):
        for p in range(positions):
            if not bool(valid[b, p]):
                continue
            guess = preds[b, p].float()
            target = target_latents[b, p].float()
            source = source_latents[b, p].float()
            if p == 0:
                previous = source
            else:
                previous = feedback[b, p - 1].float()
            step_real = target - source
            step_from_real = guess - source
            step_generated = guess - previous

            truth = target_frames[b, p]
            image = frames[b, p].float()
            mse = float((image - truth).pow(2).mean())
            copy = real[b, SUPERVISE_START - 1 + p]
            copy_mse = float((copy - truth).pow(2).mean())
            copy_l1 = float((copy - truth).abs().mean())
            latent_mse = float((guess - target).pow(2).mean())
            copy_latent_mse = float((source - target).pow(2).mean())
            drift = feedback[b, p].float() - guess
            row = {
                "clip": int(b),
                "video": int(videos[b]),
                "position": int(p),
                "latent_mse": latent_mse,
                "copy_latent_mse": copy_latent_mse,
                "nmse": float(((guess - target) / scale).pow(2).mean()),
                "l1": float((image - truth).abs().mean()),
                "mse": mse,
                "psnr": 10.0 * float(np.log10(1.0 / max(mse, 1e-12))),
                "copy_l1": copy_l1,
                "copy_mse": copy_mse,
                "copy_psnr": 10.0 * float(
                    np.log10(1.0 / max(copy_mse, 1e-12))),
                "step_cos_realprev": _cosine(step_from_real, step_real),
                "step_ratio_realprev": _ratio(step_from_real, step_real),
                "step_cos_generated": _cosine(step_generated, step_real),
                "step_ratio_generated": _ratio(step_generated, step_real),
                "feedback_latent_mse": float(drift.pow(2).mean()),
                "feedback_nmse": float(((drift / scale).pow(2)).mean()),
                "feedback_ratio": _ratio(drift, step_real),
                "feedback_cos": _cosine(drift, step_real),
                "mse_copy_ratio": float(
                    latent_mse / max(copy_latent_mse, 1e-12)),
                "projection_residual": float(residual[b, p]),
            }
            for key, value in row.items():
                rows[key].append(value)


def _pack(values: Sequence[float], videos: Sequence[int], *,
          draws: int, seed: int) -> dict[str, object]:
    if not values:
        return {"value": None, "ci": None}
    mask = np.ones(len(values), dtype=bool)
    return median_ci(values, mask, videos, draws=draws, seed=seed)


def summarize_tt(rows: Mapping[str, list[Any]], positions: int, *,
                 draws: int, seed: int) -> dict[str, Any]:
    keys = list(TT_ROW_KEYS) + list(FEEDBACK_KEYS)
    keys = [key for key in dict.fromkeys(keys) if key in rows]
    clips = np.asarray(rows["clip"], dtype=int)
    pos = np.asarray(rows["position"], dtype=int)
    vids = np.asarray(rows["video"], dtype=int)

    def entry(selection: np.ndarray) -> dict[str, Any]:
        chunk: dict[str, Any] = {"n": int(selection.sum())}
        for key in keys:
            values = np.asarray(rows[key], dtype=float)[selection]
            chunk[key] = _pack(values.tolist(), vids[selection].tolist(),
                               draws=draws, seed=seed)
        return chunk

    steps: dict[str, Any] = {}
    for p in range(positions):
        chunk = entry(pos == p)
        chunk["t"] = SUPERVISE_START + p
        steps[str(p)] = chunk
    overall = entry(np.ones(len(clips), dtype=bool))
    return {"steps": steps, "overall": overall}


def _aggregate(rows: Mapping[str, list[Any]],
               summary: Mapping[str, Any]) -> dict[str, Any]:
    def arr(key: str) -> np.ndarray:
        return np.asarray(rows[key], dtype=float)

    overall = summary["overall"]
    latent_mean = float(arr("latent_mse").mean())
    copy_mean = float(arr("copy_latent_mse").mean())
    latent_median = overall.get("latent_mse", {}).get("value")
    copy_median = overall.get("copy_latent_mse", {}).get("value")
    ratio_of_medians = (
        float(latent_median) / float(copy_median)
        if latent_median is not None and copy_median else None)

    def median_value(key: str) -> float | None:
        payload = overall.get(key)
        if isinstance(payload, Mapping):
            value = payload.get("value")
            return float(value) if value is not None else None
        return None

    return {
        "n": int(len(rows["clip"])),
        "latent_mse_mean": latent_mean,
        "copy_latent_mse_mean": copy_mean,
        "nmse_mean": float(arr("nmse").mean()),
        "mse_copy_ratio_of_means": float(
            latent_mean / max(copy_mean, 1e-12)),
        "mse_over_copy_ratio_of_medians": ratio_of_medians,
        "mse_copy_ratio_median": median_value("mse_copy_ratio"),
        "projection_residual_mean": float(arr("projection_residual").mean()),
        "projection_residual_median": median_value("projection_residual"),
        "psnr_mean": float(arr("psnr").mean()),
        "feedback_ratio_median": median_value("feedback_ratio"),
        "feedback_cos_median": median_value("feedback_cos"),
    }


def run_rollout(root: Path, *, external: Mapping[str, str] | None = None,
                device: str = "cuda", codecs: Sequence[str] = CODECS,
                methods: Sequence[str] = METHODS, batch: int = 16,
                micro_batch_override: int = 0,
                encode_batch: int = 8, frame_batch: int = 32,
                bootstrap_draws: int = BOOTSTRAP_DRAWS,
                bootstrap_seed: int = BOOTSTRAP_SEED,
                seed: int = SEED, force: bool = False) -> dict[str, Any]:
    root = Path(root)
    external = dict(external) if external is not None else resolve_external(root)
    locked = load_locked(root)
    plan, valid = build_formal_plan(root, external)
    scenes = [spec.scene for spec in plan]
    pixels = load_group(plan, STRIDE, SIZE)
    real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3)
            .float().div_(255.0))
    eval_params = {
        "radius": 24,
        "margin": 6,
        "threshold": 0.08,
        "min_area": 40,
        "bootstrap_draws": int(bootstrap_draws),
        "bootstrap_seed": int(bootstrap_seed),
    }
    written: dict[str, Any] = {}

    for method in methods:
        for codec_name in codecs:
            output = rollout_metrics_path(root, method, codec_name, seed)
            if output.is_file() and not force:
                print(f"skip existing {output}", flush=True)
                continue
            started = time.time()
            codec = load_codec(codec_name, external, device=device, size=SIZE)
            state, model, sigma, checkpoint = load_f0(
                root, codec_name, external, device=device, seed=seed)
            micro_batch = int(locked[codec_name][method]["micro_batch"]) \
                if not micro_batch_override else int(micro_batch_override)
            lr = float(locked[codec_name][method]["lr"])
            proj_steps = int(locked[codec_name][method]["steps"])
            if proj_steps != K_MAIN:
                raise RuntimeError(
                    f"locked steps {proj_steps} != main budget K={K_MAIN}")
            latents = latent_of(pixels, codec, encode_batch, frame_batch, SIZE)
            print(f"rollout {method} {codec_name} seed {seed}: "
                  f"{len(plan)} clips, lr={lr:g}, K={proj_steps}, "
                  f"micro_batch={micro_batch}, batch={batch}", flush=True)

            frames_store = torch.empty(
                (len(plan), POSITIONS, 3, SIZE, SIZE), dtype=torch.float16)
            rows: dict[str, list[Any]] = {
                key: [] for key in
                list(ROW_META) + list(TT_ROW_KEYS) + list(FEEDBACK_KEYS)
            }
            clips = len(plan)
            for start in range(0, clips, int(batch)):
                stop = min(clips, start + int(batch))
                history = latents[start:stop, :SUPERVISE_START].to(device)
                preds, decoded, feedbacks, residuals = tt_pixel_rollout(
                    model, codec, history, POSITIONS, method=method, lr=lr,
                    proj_steps=proj_steps, micro_batch=micro_batch)
                frames_store[start:stop] = decoded
                accumulate_tt_rows(
                    rows, preds=preds, feedback=feedbacks,
                    residual=residuals, frames=frames_store[start:stop],
                    latents=latents[start:stop], real=real[start:stop],
                    valid=valid[start:stop], videos=scenes[start:stop],
                    sigma=sigma)
                print(f"  rollout {stop}/{clips}  "
                      f"{time.time() - started:.0f}s", flush=True)

            summary = summarize_tt(
                rows, POSITIONS, draws=int(bootstrap_draws),
                seed=int(bootstrap_seed))
            summary["aggregate"] = _aggregate(rows, summary)
            kinematics = position_kinematics(
                frames_store, real, scenes, eval_params, device)
            for p in range(POSITIONS):
                summary["steps"][str(p)].update(kinematics[str(p)])

            metrics = {
                "schema_version": 1,
                "experiment": f"rollout_{method}",
                "feedback": method,
                "job": f"ttproj_rollout[{method},{codec_name},seed={seed}]",
                "codec": codec_name,
                "seed": int(seed),
                "checkpoint": str(checkpoint),
                "checkpoint_step": int(state.get("step", 0)),
                "operator": {
                    "method": method,
                    "lr": lr,
                    "steps": proj_steps,
                    "micro_batch": micro_batch,
                    "alpha": ALPHA if method == "tt_pixel" else None,
                    "projection": (
                        "TT-Pixel PGD pixel optimization initialized from "
                        "clamp(D0(zhat),0,1); objective mean_L1 + "
                        "1.0*relative_latent_mse"
                        if method == "tt_pixel" else
                        "TT-Latent latent preimage optimization with STE clamp; "
                        "objective relative_latent_mse"
                    ),
                    "encoder": "frozen E_c",
                    "decoder_init": "original D0",
                    "predictor": "frozen F0",
                },
                "data": {
                    "clips": clips,
                    "videos": len(set(scenes)),
                    "positions": POSITIONS,
                    "plan_sha256": plan_digest(plan),
                    "entry_masked": int((~valid).sum()),
                    "stride": STRIDE,
                    "size": SIZE,
                },
                "summary": summary,
                "elapsed_s": round(time.time() - started, 1),
            }
            write_json_file(output, metrics)
            written[f"{method}:{codec_name}"] = {
                "nmse": summary["overall"]["nmse"]["value"],
                "psnr": summary["overall"]["psnr"]["value"],
                "mse_copy_ratio_median": summary["aggregate"][
                    "mse_copy_ratio_median"],
                "residual_median": summary["aggregate"][
                    "projection_residual_median"],
                "elapsed_s": metrics["elapsed_s"],
            }
            print(f"wrote {output} in {metrics['elapsed_s']}s", flush=True)
            del codec, model, latents, frames_store, rows
            clear_cuda()

    return written


__all__ = [
    "TT_ROW_KEYS",
    "accumulate_tt_rows",
    "run_rollout",
    "summarize_tt",
    "tt_pixel_rollout",
]
