"""Cross-encoder handoff protocols P1, P2 and P3.

Protocol (``prefix`` predicted frames):

    GT frames 0..2              real pixels encoded by each model's own E
    giver A                     predicts the prefix with its own F and G
    receiver B                  E_B encodes those pixels, keeps them in the
                                history, then continues with pixel feedback
    B                           predicts the remaining frames; every own
                                prediction is decoded by B's G and re-encoded
                                by E_B before it enters the history

P1 changes only the giver's decoder; the receiver keeps its original G.
P2 gives both sides their own D2 decoder.  P3 is the D1 fidelity control.
The additional P1[D3]/P1[D4]/P2[D4]/P3[D3] variants use the perceptual
decoder arms.  Metrics live in the receiver's latent space and at the
receiver's pixel interface, so only receivers can be compared directly.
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
    POSITIONS,
    entry_valid_mask,
    load_group,
    make_filtered_plan,
    plan_digest,
)
from ..errors import ExecutionError
from ..eval.kinematics import median_ci, position_kinematics
from ..eval.rollout import (
    FEEDBACK_KEYS,
    ROW_KEYS,
    ROW_META,
    pixel_rollout,
    summarize,
)
from ..models.predictor import CONTEXT_FRAMES, SUPERVISE_START
from ..runner import RunnerContext
from ..training.latents import latent_of
from ..util import write_json
from .common import (
    load_decoder,
    load_predictor,
    merge_params,
    reject_unknown,
    resolve_device,
)

KINDS = {
    "handoff_p1_old": {
        "protocol": "P1",
        "arm": "old",
        "giver_decoder": None,
        "receiver_decoder": None,
        "artifact": "handoff.p1.old.metrics",
    },
    "handoff_p1_a0": {
        "protocol": "P1",
        "arm": "a0",
        "giver_decoder": "decoder.recon.final",
        "receiver_decoder": None,
        "artifact": "handoff.p1.a0.metrics",
    },
    "handoff_p1_a1": {
        "protocol": "P1",
        "arm": "a1",
        "giver_decoder": "decoder.idem.final",
        "receiver_decoder": None,
        "artifact": "handoff.p1.a1.metrics",
    },
    "handoff_p2_a1": {
        "protocol": "P2",
        "arm": "a1",
        "giver_decoder": "decoder.idem.final",
        "receiver_decoder": "decoder.idem.final",
        "artifact": "handoff.p2.a1.metrics",
    },
    "handoff_p3_a0": {
        "protocol": "P3",
        "arm": "a0",
        "giver_decoder": "decoder.recon.final",
        "receiver_decoder": "decoder.recon.final",
        "artifact": "handoff.p3.a0.metrics",
    },
    "handoff_p1_d3": {
        "protocol": "P1",
        "arm": "D3",
        "giver_decoder": "decoder.perc.final",
        "receiver_decoder": None,
        "artifact": "handoff.p1.d3.metrics",
    },
    "handoff_p1_d4": {
        "protocol": "P1",
        "arm": "D4",
        "giver_decoder": "decoder.perc_idem.final",
        "receiver_decoder": None,
        "artifact": "handoff.p1.d4.metrics",
    },
    "handoff_p2_d4": {
        "protocol": "P2",
        "arm": "D4",
        "giver_decoder": "decoder.perc_idem.final",
        "receiver_decoder": "decoder.perc_idem.final",
        "artifact": "handoff.p2.d4.metrics",
    },
    "handoff_p3_d3": {
        "protocol": "P3",
        "arm": "D3",
        "giver_decoder": "decoder.perc.final",
        "receiver_decoder": "decoder.perc.final",
        "artifact": "handoff.p3.d3.metrics",
    },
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
        "prefix": 1,
        "batch": 16,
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
                   {"prefix", "batch", "encode_batch", "frame_batch",
                    "decode_chunk", "device", "radius", "margin", "threshold",
                    "min_area", "bootstrap_draws", "bootstrap_seed"})
    data = merged["data"]
    evaluation = merged["eval"]
    if int(data["size"]) != 256:
        raise ExecutionError(f"{experiment} currently requires size == 256")
    if int(data["clips"]) <= 0:
        raise ExecutionError(f"{experiment}.data.clips must be positive")
    if int(data["offset"]) < 0:
        raise ExecutionError(f"{experiment}.data.offset must be >= 0")
    prefix = int(evaluation["prefix"])
    if prefix < 1 or prefix >= POSITIONS:
        raise ExecutionError(
            f"{experiment}.eval.prefix must be in [1, {POSITIONS - 1}]")
    for key in ("batch", "encode_batch", "frame_batch", "decode_chunk"):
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


def _artifact_path(ctx: RunnerContext, artifact_id: str,
                   codec_name: str) -> Path:
    for state in ctx.job.requirements:
        if (state.requirement.kind == "artifact"
                and state.requirement.ref == artifact_id
                and state.artifact is not None
                and state.artifact.selector.get("codec") == codec_name):
            return state.artifact.path
    raise ExecutionError(
        f"no resolved prerequisite {artifact_id} for codec {codec_name!r}")


@torch.no_grad()
def _encode_images(codec, images: torch.Tensor, chunk: int) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for piece in images.split(chunk):
        out.append(codec.encode(piece.to(codec.device).float()).cpu())
    return torch.cat(out)


def _new_rows() -> dict[str, list[Any]]:
    keys = ROW_META + ROW_KEYS + FEEDBACK_KEYS + ("t",)
    return {key: [] for key in keys}


def _subset_rows(rows: dict[str, list[Any]],
                 minimum_position: int) -> dict[str, list[Any]]:
    keep = [index for index, position in enumerate(rows["position"])
            if position >= minimum_position]
    return {key: [values[index] for index in keep]
            for key, values in rows.items()}


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float((a * b).sum() / (na * nb))


def _ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a.norm() / b.norm().clamp_min(1e-8))


def _collect_rows(
    rows: dict[str, list[Any]], *,
    preds: torch.Tensor,
    feedback: torch.Tensor,
    previous: torch.Tensor,
    frames: torch.Tensor,
    latents: torch.Tensor,
    real: torch.Tensor,
    valid: np.ndarray,
    scenes: list[int],
    clip_start: int,
    sigma: torch.Tensor,
    offset: int,
    start_p: int,
) -> None:
    """Append handoff rows.

    ``preds``/``feedback``/``previous`` hold the ``steps`` predictions that
    start at absolute position ``offset``.  ``previous`` is the latent that
    actually entered the history before each prediction, which can be the
    giver's re-encoded prefix rather than the receiver's real latent.
    """
    batch, steps = preds.shape[:2]
    scale = sigma.view(-1, 1, 1)
    for b in range(batch):
        clip = clip_start + b
        video = int(scenes[clip])
        for k in range(steps):
            position = offset + k
            if position < start_p or not bool(valid[clip, position]):
                continue
            guess = preds[b, k].float()
            target = latents[clip, SUPERVISE_START + position].float()
            source = latents[clip, SUPERVISE_START + position - 1].float()
            prev = previous[b, k].float()
            image = frames[b, k].float()
            truth = real[clip, SUPERVISE_START + position].float()
            copy = real[clip, SUPERVISE_START + position - 1].float()
            step_real = target - source
            step_from_real = guess - source
            step_generated = guess - prev
            mse = float((image - truth).pow(2).mean())
            copy_mse = float((copy - truth).pow(2).mean())
            row = {
                "clip": int(clip),
                "video": video,
                "position": int(position),
                "t": SUPERVISE_START + position,
                "latent_mse": float((guess - target).pow(2).mean()),
                "copy_latent_mse": float((source - target).pow(2).mean()),
                "nmse": float(((guess - target) / scale).pow(2).mean()),
                "l1": float((image - truth).abs().mean()),
                "mse": mse,
                "psnr": 10.0 * float(np.log10(1.0 / max(mse, 1e-12))),
                "copy_l1": float((copy - truth).abs().mean()),
                "copy_mse": copy_mse,
                "copy_psnr": 10.0 * float(
                    np.log10(1.0 / max(copy_mse, 1e-12))),
                "step_cos_realprev": _cosine(step_from_real, step_real),
                "step_ratio_realprev": _ratio(step_from_real, step_real),
                "step_cos_generated": _cosine(step_generated, step_real),
                "step_ratio_generated": _ratio(step_generated, step_real),
            }
            drift = feedback[b, k].float() - guess
            row["feedback_latent_mse"] = float(drift.pow(2).mean())
            row["feedback_nmse"] = float(((drift / scale).pow(2)).mean())
            row["feedback_ratio"] = _ratio(drift, step_real)
            row["feedback_cos"] = _cosine(drift, step_real)
            for key, value in row.items():
                rows[key].append(value)


def _value(entry: dict[str, Any], key: str) -> float | None:
    payload = entry.get(key)
    if not isinstance(payload, dict):
        return None
    return payload.get("value")


def _compare_entry(cross: dict[str, Any], self_: dict[str, Any], *,
                   t: int | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {"n": int(cross.get("n", 0))}
    if t is not None:
        item["t"] = t
    for key in ("latent_mse", "nmse", "l1"):
        cross_value = _value(cross, key)
        self_value = _value(self_, key)
        item[f"{key}_ratio"] = (
            cross_value / self_value
            if cross_value is not None and self_value else None)
    cross_psnr = _value(cross, "psnr")
    self_psnr = _value(self_, "psnr")
    item["psnr_delta"] = (
        cross_psnr - self_psnr
        if cross_psnr is not None and self_psnr is not None else None)
    cross_copy = _value(cross, "copy_latent_mse")
    self_copy = _value(self_, "copy_latent_mse")
    cross_mse = _value(cross, "latent_mse")
    self_mse = _value(self_, "latent_mse")
    item["mse_over_copy"] = (
        cross_mse / cross_copy
        if cross_mse is not None and cross_copy else None)
    item["self_mse_over_copy"] = (
        self_mse / self_copy
        if self_mse is not None and self_copy else None)
    return item


def _compare(cross: dict[str, Any], self_: dict[str, Any],
             positions: range) -> dict[str, Any]:
    result = {"steps": {},
              "overall": _compare_entry(cross["overall"], self_["overall"])}
    for position in positions:
        result["steps"][str(position)] = _compare_entry(
            cross["steps"][str(position)], self_["steps"][str(position)],
            t=SUPERVISE_START + position)
    return result


def _paired_compare(cross_rows: dict[str, list[Any]],
                    self_rows: dict[str, list[Any]], positions: range, *,
                    draws: int, seed: int) -> dict[str, Any]:
    cross_at = {
        (int(clip), int(position)): index
        for index, (clip, position) in enumerate(
            zip(cross_rows["clip"], cross_rows["position"]))
    }
    self_at = {
        (int(clip), int(position)): index
        for index, (clip, position) in enumerate(
            zip(self_rows["clip"], self_rows["position"]))
    }
    result: dict[str, Any] = {"steps": {}}
    for position in positions:
        pairs = [(index, self_at[key]) for key, index in cross_at.items()
                 if key[1] == position and key in self_at]
        if not pairs:
            result["steps"][str(position)] = {"n": 0}
            continue
        videos = [int(cross_rows["video"][index]) for index, _ in pairs]
        ones = np.ones(len(pairs), dtype=bool)
        entry: dict[str, Any] = {"n": len(pairs),
                                 "t": SUPERVISE_START + position}
        for key in ("latent_mse", "nmse", "l1"):
            cross_values = np.asarray(
                [cross_rows[key][index] for index, _ in pairs], dtype=float)
            self_values = np.asarray(
                [self_rows[key][index] for _, index in pairs], dtype=float)
            ratios = cross_values / np.maximum(self_values, 1e-12)
            entry[f"{key}_ratio"] = median_ci(
                ratios, ones, videos, draws=draws, seed=seed)
        cross_psnr = np.asarray(
            [cross_rows["psnr"][index] for index, _ in pairs], dtype=float)
        self_psnr = np.asarray(
            [self_rows["psnr"][index] for _, index in pairs], dtype=float)
        entry["psnr_delta"] = median_ci(
            cross_psnr - self_psnr, ones, videos, draws=draws, seed=seed)
        result["steps"][str(position)] = entry
    return result


def run(ctx: RunnerContext, experiment: str) -> dict[str, Any]:
    if experiment not in KINDS:
        raise ExecutionError(f"unknown handoff experiment {experiment!r}")
    spec = KINDS[experiment]
    merged = params(ctx, experiment)
    data_params = merged["data"]
    eval_params = merged["eval"]
    giver = ctx.job.selector.get("giver")
    receiver = ctx.job.selector.get("receiver")
    seed = ctx.job.seed
    if not giver or not receiver:
        raise ExecutionError(f"{experiment} requires giver and receiver selectors")
    if seed is None:
        raise ExecutionError(f"{experiment} requires a seed selector")
    if giver == receiver:
        print(f"{experiment}: giver == receiver ({giver}); "
              "this is the self condition, not a cross-encoder handoff",
              flush=True)

    prefix = int(eval_params["prefix"])
    giver_f = _artifact_path(ctx, "f_nmse.final", giver)
    receiver_f = _artifact_path(ctx, "f_nmse.final", receiver)
    giver_decoder = (_artifact_path(ctx, spec["giver_decoder"], giver)
                     if spec["giver_decoder"] else None)
    receiver_decoder = (_artifact_path(ctx, spec["receiver_decoder"], receiver)
                        if spec["receiver_decoder"] else None)
    output = _output_path(ctx, spec["artifact"])

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data_params["stride"])
    size = int(data_params["size"])
    device = resolve_device(experiment, eval_params)
    started = time.time()
    cv2.setNumThreads(1)
    try:
        total = int(data_params["offset"]) + int(data_params["clips"])
        plan = make_filtered_plan(
            total, "validation", int(data_params["eval_seed"]),
            stride, root)[int(data_params["offset"]):]
        valid = entry_valid_mask(
            plan, include_entry=bool(data_params["include_entry"]))
        scenes = [item.scene for item in plan]
        print(f"{experiment} {giver}->{receiver} seed {seed}: "
              f"{len(plan)} clips, prefix {prefix}, "
              f"{int((~valid).sum())} supervision positions masked", flush=True)
        pixels = load_group(plan, stride, size)
        real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).float()
                / 255.0).half()

        # ---- Giver: predict the prefix from its own GT history. ----
        giver_codec = build_codec(giver, ctx.config.external, device=device,
                                  resolution=size)
        giver_state, giver_model, _ = load_predictor(
            giver_f, giver, device)
        giver_decoder_step = (
            load_decoder(giver_codec, giver_decoder, giver, "giver")
            if giver_decoder else None)
        z_giver = latent_of(pixels, giver_codec,
                            int(eval_params["encode_batch"]),
                            int(eval_params["frame_batch"]), size)
        x_giver = torch.empty(
            (len(plan), prefix, 3, size, size), dtype=torch.float16)
        batch = int(eval_params["batch"])
        for start in range(0, len(plan), batch):
            stop = min(len(plan), start + batch)
            history = z_giver[start:stop, :SUPERVISE_START].to(device)
            _, frames, _ = pixel_rollout(
                giver_model, giver_codec, history, prefix,
                decode_chunk=int(eval_params["decode_chunk"]),
                encode_chunk=int(eval_params["encode_batch"]))
            x_giver[start:stop] = frames
            print(f"  giver {stop}/{len(plan)}  "
                  f"{time.time() - started:.0f}s", flush=True)
        giver_f_step = int(giver_state.get("step", 0))
        del z_giver, giver_model, giver_codec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- Receiver: encode the giver's pixels and continue. ----
        receiver_codec = build_codec(receiver, ctx.config.external,
                                     device=device, resolution=size)
        receiver_state, receiver_model, sigma = load_predictor(
            receiver_f, receiver, device)
        receiver_decoder_step = (
            load_decoder(receiver_codec, receiver_decoder, receiver,
                         "receiver")
            if receiver_decoder else None)
        z_receiver = latent_of(pixels, receiver_codec,
                               int(eval_params["encode_batch"]),
                               int(eval_params["frame_batch"]), size)
        channels = receiver_codec.channels
        hw = receiver_codec.hw
        z_cross = _encode_images(
            receiver_codec, x_giver.flatten(0, 1),
            int(eval_params["encode_batch"])).reshape(
                len(plan), prefix, channels, hw, hw)
        cross_rows = _new_rows()
        self_rows = _new_rows()
        cross_frames = torch.empty(
            (len(plan), POSITIONS, 3, size, size), dtype=torch.float16)
        self_frames = torch.empty_like(cross_frames)
        cross_frames[:, :prefix] = x_giver
        steps = POSITIONS - prefix
        for start in range(0, len(plan), batch):
            stop = min(len(plan), start + batch)

            history = torch.cat(
                [z_receiver[start:stop, :SUPERVISE_START],
                 z_cross[start:stop]], dim=1)[:, -CONTEXT_FRAMES:]
            preds_cross, frames_cross, feedback_cross = pixel_rollout(
                receiver_model, receiver_codec, history.to(device), steps,
                decode_chunk=int(eval_params["decode_chunk"]),
                encode_chunk=int(eval_params["encode_batch"]))
            previous_cross = torch.cat(
                [z_cross[start:stop, prefix - 1:prefix],
                 feedback_cross[:, :-1]], dim=1)
            _collect_rows(
                cross_rows, preds=preds_cross, feedback=feedback_cross,
                previous=previous_cross, frames=frames_cross,
                latents=z_receiver, real=real, valid=valid, scenes=scenes,
                clip_start=start, sigma=sigma, offset=prefix,
                start_p=prefix)
            cross_frames[start:stop, prefix:] = frames_cross

            history_self = z_receiver[
                start:stop, :SUPERVISE_START].to(device)
            preds_self, frames_self, feedback_self = pixel_rollout(
                receiver_model, receiver_codec, history_self, POSITIONS,
                decode_chunk=int(eval_params["decode_chunk"]),
                encode_chunk=int(eval_params["encode_batch"]))
            previous_self = torch.cat(
                [z_receiver[start:stop,
                            SUPERVISE_START - 1:SUPERVISE_START],
                 feedback_self[:, :-1]], dim=1)
            _collect_rows(
                self_rows, preds=preds_self, feedback=feedback_self,
                previous=previous_self, frames=frames_self,
                latents=z_receiver, real=real, valid=valid, scenes=scenes,
                clip_start=start, sigma=sigma, offset=0, start_p=0)
            self_frames[start:stop] = frames_self
            print(f"  receiver {stop}/{len(plan)}  "
                  f"{time.time() - started:.0f}s", flush=True)

        draws = int(eval_params["bootstrap_draws"])
        bootstrap_seed = int(eval_params["bootstrap_seed"])
        positions = range(prefix, POSITIONS)
        cross_summary = summarize(
            cross_rows, POSITIONS, draws=draws, seed=bootstrap_seed)
        self_summary = summarize(
            self_rows, POSITIONS, draws=draws, seed=bootstrap_seed)
        self_matched = summarize(
            _subset_rows(self_rows, prefix), POSITIONS,
            draws=draws, seed=bootstrap_seed)
        comparison = _compare(cross_summary, self_matched, positions)
        paired = _paired_compare(
            cross_rows, self_rows, positions,
            draws=draws, seed=bootstrap_seed)
        cross_kinematics = position_kinematics(
            cross_frames, real, scenes, eval_params, device)
        self_kinematics = position_kinematics(
            self_frames, real, scenes, eval_params, device)

        metrics = {
            "schema_version": 1,
            "experiment": experiment,
            "protocol": spec["protocol"],
            "decoder_arm": spec["arm"],
            "job": ctx.job.key,
            "giver": giver,
            "receiver": receiver,
            "seed": int(seed),
            "checkpoints": {
                "giver_f": str(giver_f),
                "receiver_f": str(receiver_f),
                "giver_f_step": giver_f_step,
                "receiver_f_step": int(receiver_state.get("step", 0)),
                "giver_decoder": (str(giver_decoder)
                                  if giver_decoder else None),
                "receiver_decoder": (str(receiver_decoder)
                                     if receiver_decoder else None),
                "giver_decoder_step": giver_decoder_step,
                "receiver_decoder_step": receiver_decoder_step,
            },
            "data": {
                "clips": len(plan),
                "videos": len(set(scenes)),
                "positions": POSITIONS,
                "prefix": prefix,
                "plan_sha256": plan_digest(plan),
                "entry_masked": int((~valid).sum()),
                "stride": stride,
                "size": size,
            },
            "conditions": {
                "cross": {
                    "start": SUPERVISE_START + prefix,
                    "summary": cross_summary,
                    "kinematics": cross_kinematics,
                },
                "self": {
                    "start": SUPERVISE_START,
                    "summary": self_summary,
                    "matched": self_matched,
                    "kinematics": self_kinematics,
                },
            },
            "comparison": {
                "cross_over_self": comparison,
                "paired": paired,
            },
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(output, metrics)
        print(f"wrote {output} in {time.time() - started:.0f}s", flush=True)
        overall = comparison["overall"]
        return {
            "cross_nmse": _value(cross_summary["overall"], "nmse"),
            "cross_l1": _value(cross_summary["overall"], "l1"),
            "cross_over_self_nmse": overall.get("nmse_ratio"),
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["KINDS", "run"]
