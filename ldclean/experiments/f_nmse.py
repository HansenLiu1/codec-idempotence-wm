"""Train one frozen-codec NMSE predictor F.

The runner is deliberately explicit: it owns the data plan, the codec, the F
model, the NMSE loss, validation metrics and the three declared artifacts
(``final.pt``, ``metrics.json``, ``run.json``).
"""

from __future__ import annotations

import copy
import gc
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    FILTER_VERSION,
    entry_valid_mask,
    filter_clean_plan,
    load_group,
    make_filtered_plan,
    make_plan,
    plan_digest,
    total_clips,
)
from ..errors import ExecutionError
from ..eval.features import DecoderFeatureDistance
from ..models.predictor import (
    CONTEXT_FRAMES,
    SUPERVISE_END,
    SUPERVISE_START,
    Predictor,
)
from ..runner import RunnerContext
from ..training.latents import (
    channel_std,
    evaluate_latent,
    latent_of,
    lr_at,
    masked_nmse,
)
from ..util import now_iso, write_json

DEFAULTS: dict[str, Any] = {
    "data": {
        "stride": 4,
        "size": 256,
        "data_seed": 20261127,
        "eval_seed": 20261128,
        "sigma_seed": 20261128,
        "dev_clips": 256,
        "dev_offset": 0,
        "limit_clips": 0,
        "include_entry": False,
    },
    "model": {
        "depth": 6,
        "heads": 0,
        "time_pos": False,
    },
    "train": {
        "epochs": 3,
        "batch": 32,
        "stage_steps": 50,
        "micro_batch": 0,
        "lr": 6e-4,
        "warmup_frac": 0.05,
        "min_lr_frac": 0.0,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "encode_batch": 8,
        "frame_batch": 32,
        "threads": 8,
        "device": "cuda",
        "log_every": 10,
        "eval_every_groups": 1,
        "eval_chunk": 16,
        "lpips_weight": 0.1,
        "decode_chunk": 8,
    },
    "sigma": {"clips": 256},
}

EXPERIMENT_ARMS = {
    "f_nmse": "F0",
    "f_pixel": "F1",
    "f_pixel_ft": "F2",
    "f_roundtrip": "F3",
    "f_roundtrip_ft": "F4",
    "f_nmse_ft": "F5",
    "f_mixed_ft": "F6",
}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "F0": {"loss": "nmse", "init": False, "epochs": 3, "lr": 6e-4},
    "F1": {"loss": "pixel_perc", "init": False, "epochs": 3, "lr": 6e-4},
    "F2": {"loss": "pixel_perc", "init": True, "epochs": 1, "lr": 1e-4},
    "F3": {"loss": "roundtrip_perc", "init": False, "epochs": 3, "lr": 6e-4},
    "F4": {"loss": "roundtrip_perc", "init": True, "epochs": 1, "lr": 1e-4},
    "F5": {"loss": "nmse", "init": True, "epochs": 1, "lr": 1e-4},
    "F6": {"loss": "mixed", "init": True, "epochs": 1, "lr": 1e-4},
}


class _Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"[{now_iso()}] {message}"
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _unknown(section: str, values: Mapping[str, Any],
             allowed: set[str]) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ExecutionError(
            f"f_nmse.{section}: unknown key(s) {unknown}; "
            f"allowed {sorted(allowed)}")


def _params(ctx: RunnerContext) -> dict[str, Any]:
    raw = dict(ctx.params or {})
    mapped = EXPERIMENT_ARMS.get(ctx.job.experiment)
    arm = str(raw.get("arm") or mapped or "F0")
    if mapped is not None and arm != mapped:
        raise ExecutionError(
            f"f_nmse: experiment {ctx.job.experiment!r} maps to {mapped}, "
            f"but params.arm is {arm!r}")
    if arm not in ARM_SPECS:
        raise ExecutionError(
            f"f_nmse: unknown arm {arm!r}; expected {sorted(ARM_SPECS)}")
    spec = ARM_SPECS[arm]
    params = _merge(copy.deepcopy(DEFAULTS), raw)
    params["arm"] = arm
    raw_train = raw.get("train")
    raw_train = raw_train if isinstance(raw_train, Mapping) else {}
    if "epochs" not in raw_train:
        params["train"]["epochs"] = int(spec["epochs"])
    if "lr" not in raw_train:
        params["train"]["lr"] = float(spec["lr"])
    _unknown("data", params["data"],
             {"stride", "size", "data_seed", "eval_seed", "sigma_seed",
              "dev_clips", "dev_offset", "limit_clips", "include_entry"})
    _unknown("model", params["model"], {"depth", "heads", "time_pos"})
    _unknown("train", params["train"],
             {"epochs", "batch", "stage_steps", "micro_batch", "lr",
              "warmup_frac", "min_lr_frac", "weight_decay", "grad_clip",
              "encode_batch", "frame_batch", "threads", "device", "log_every",
              "eval_every_groups", "eval_chunk", "lpips_weight",
              "decode_chunk"})
    _unknown("sigma", params["sigma"], {"clips"})
    data = params["data"]
    if int(data["size"]) != 256:
        raise ExecutionError("f_nmse currently requires data.size == 256")
    if int(data["stride"]) <= 0:
        raise ExecutionError("f_nmse.data.stride must be positive")
    if int(data["dev_clips"]) <= 0:
        raise ExecutionError("f_nmse.data.dev_clips must be positive")
    if int(data["limit_clips"]) < 0:
        raise ExecutionError("f_nmse.data.limit_clips must be >= 0")
    train = params["train"]
    if int(train["epochs"]) <= 0 or int(train["stage_steps"]) <= 0:
        raise ExecutionError("f_nmse.train.epochs/stage_steps must be positive")
    if int(train["batch"]) <= 0:
        raise ExecutionError("f_nmse.train.batch must be positive")
    micro = int(train["micro_batch"])
    if micro < 0 or (micro and int(train["batch"]) % micro):
        raise ExecutionError("f_nmse.train.micro_batch must divide batch")
    if int(train["eval_every_groups"]) <= 0:
        raise ExecutionError("f_nmse.train.eval_every_groups must be positive")
    if float(train["lpips_weight"]) < 0:
        raise ExecutionError("f_nmse.train.lpips_weight must be >= 0")
    if int(train["decode_chunk"]) <= 0:
        raise ExecutionError("f_nmse.train.decode_chunk must be positive")
    if int(params["sigma"]["clips"]) <= 0:
        raise ExecutionError("f_nmse.sigma.clips must be positive")
    return params


def _outputs(ctx: RunnerContext) -> dict[str, Path]:
    return {item.id: item.path for item in ctx.job.produces}


def _find_artifact(outputs: Mapping[str, Path], suffix: str) -> Path:
    matches = [path for key, path in outputs.items() if key.endswith(suffix)]
    if len(matches) != 1:
        raise ExecutionError(
            f"catalog must declare exactly one artifact ending with {suffix!r}")
    return matches[0]


def _codec_device(params: Mapping[str, Any]) -> str:
    requested = str(params["train"]["device"])
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise ExecutionError("f_nmse requested CUDA but it is not available")
    return requested


def _target_pixels(pixels: np.ndarray, start: int, count: int,
                   device: str) -> torch.Tensor:
    """Group pixels ``[N,8,H,W,3]`` -> supervised ``[n,5,3,H,W]`` in [0,1]."""
    chunk = pixels[start:start + count, SUPERVISE_START:SUPERVISE_END]
    tensor = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
    return tensor.float().div_(255.0).permute(0, 1, 4, 2, 3)


def _pixel_terms(
    codec,
    distance: DecoderFeatureDistance,
    pred: torch.Tensor,
    target_latent: torch.Tensor,
    target_pixels: torch.Tensor,
    keep: torch.Tensor,
    *,
    mode: str,
    beta: float,
    decode_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return detached L1, feature loss and their weighted gradient w.r.t. pred.

    Only the predictor is trainable. Compute each codec chunk's input
    gradient independently so its activations can be freed before the next
    chunk. The caller sends the assembled gradient through the predictor.
    """
    indices = keep.flatten().nonzero(as_tuple=True)[0]
    l1_total = pred.new_zeros(())
    perceptual_total = pred.new_zeros(())
    gradient = torch.zeros_like(pred, memory_format=torch.contiguous_format)
    if indices.numel() == 0:
        return l1_total, perceptual_total, gradient

    z_pred = pred.detach().flatten(0, 1).index_select(0, indices)
    z_target = target_latent.detach().flatten(0, 1).index_select(0, indices)
    x_target = target_pixels.detach().flatten(0, 1).index_select(0, indices)
    z_gradient = torch.empty_like(z_pred)
    total = len(z_pred)
    for start in range(0, total, decode_chunk):
        stop = min(total, start + decode_chunk)
        weight = (stop - start) / total
        pred_piece = z_pred[start:stop].requires_grad_()
        with torch.no_grad():
            reference = distance.capture(z_target[start:stop])
        if mode == "roundtrip_perc":
            image = codec.decode(pred_piece).float().clamp(0.0, 1.0)
            features = distance.capture(codec.encode_grad(image))
        else:  # pixel_perc and mixed share the image/feature forward
            image, features = distance.decode_and_capture(pred_piece)
            image = image.float().clamp(0.0, 1.0)
        l1 = (image - x_target[start:stop]).abs().mean()
        perceptual = distance(features, reference)
        # Keep the same chunk-relative feature scale and valid-frame weights.
        loss = l1 * weight + (perceptual * weight) * beta
        piece_gradient, = torch.autograd.grad(loss, pred_piece)
        z_gradient[start:stop] = piece_gradient
        l1_total = l1_total + l1.detach() * weight
        perceptual_total = perceptual_total + perceptual.detach() * weight

    gradient.flatten(0, 1).index_copy_(0, indices, z_gradient)
    return l1_total, perceptual_total, gradient


def _requirement_path(ctx: RunnerContext, artifact_id: str,
                      codec_name: str) -> Path:
    for state in ctx.job.requirements:
        if (state.requirement.kind == "artifact"
                and state.requirement.ref == artifact_id
                and state.artifact is not None
                and state.artifact.selector.get("codec") == codec_name):
            return state.artifact.path
    raise ExecutionError(
        f"no resolved prerequisite {artifact_id} for codec {codec_name!r}")


def run(ctx: RunnerContext) -> dict[str, Any]:
    params = _params(ctx)
    data = params["data"]
    model_params = params["model"]
    train = params["train"]
    sigma_params = params["sigma"]

    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError("f_nmse requires a codec selector")
    seed = ctx.job.seed
    if seed is None:
        raise ExecutionError("f_nmse requires a seed selector")
    seed_int = int(seed)

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data["stride"])
    size = int(data["size"])
    device = _codec_device(params)
    output = _outputs(ctx)
    final_path = _find_artifact(output, ".final")
    metrics_path = _find_artifact(output, ".metrics")
    record_path = _find_artifact(output, ".record")
    arm = str(params["arm"])
    spec = ARM_SPECS[arm]
    loss_mode = str(spec["loss"])
    logger = _Logger(ctx.log_path)
    started = time.time()
    try:
        cv2.setNumThreads(1)
        torch.set_num_threads(int(train["threads"]))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

        available = total_clips("train", stride)
        candidate_pool = min(available, int(data["limit_clips"])) \
            if int(data["limit_clips"]) else available
        batch = int(train["batch"])
        stage_steps = int(train["stage_steps"])
        epochs = int(train["epochs"])

        candidates = make_plan(candidate_pool, "train", int(data["data_seed"]),
                               stride, root)
        clean_pool = filter_clean_plan(candidates)
        pool = len(clean_pool)
        if pool == 0:
            raise ExecutionError(
                "f_nmse: event filtering removed every training clip")
        epoch_plans: list[list] = []
        for epoch in range(epochs):
            order = np.random.default_rng(
                int(data["data_seed"]) + epoch).permutation(pool)
            epoch_plans.append([clean_pool[int(index)] for index in order])

        steps_per_epoch_raw = pool // batch
        groups_per_epoch = steps_per_epoch_raw // stage_steps
        if groups_per_epoch < 1:
            raise ExecutionError(
                f"pool {pool} / batch {batch} = {steps_per_epoch_raw} steps, "
                f"less than stage_steps {stage_steps}")
        steps_per_epoch = groups_per_epoch * stage_steps
        total_steps = epochs * steps_per_epoch
        warmup_steps = round(total_steps * float(train["warmup_frac"]))
        group_clips = batch * stage_steps
        micro = int(train["micro_batch"]) or batch
        accum = batch // micro

        logger(f"codec {codec_name}, seed {seed_int}, device {device}")
        logger(f"candidates {candidate_pool}, clean {pool}, "
               f"dropped {candidate_pool - pool}")
        logger(f"train pool {pool}, batch {batch}, micro {micro}, "
               f"groups/epoch {groups_per_epoch}, steps/epoch "
               f"{steps_per_epoch}, total {total_steps}, warmup {warmup_steps}")
        logger(f"data root {root}, stride {stride}, size {size}")

        logger(f"arm {arm}, loss {loss_mode}, init_from_f0 {bool(spec['init'])}")
        codec = build_codec(codec_name, ctx.config.external, device=device,
                            resolution=size)
        logger(f"codec {codec_name}: {codec.channels} channels, "
               f"{codec.parameter_count() / 1e6:.1f}M params, hw {codec.hw}")

        sigma_order = np.random.default_rng(
            int(data["sigma_seed"])).permutation(pool)
        sigma_plan = [
            clean_pool[int(index)]
            for index in sigma_order[:min(int(sigma_params["clips"]), pool)]
        ]
        init_state = None
        init_path = None
        if spec["init"]:
            init_path = _requirement_path(ctx, "f_nmse.final", codec_name)
            init_state = torch.load(
                init_path, map_location="cpu", weights_only=False)
            if init_state.get("codec") != codec_name:
                raise ExecutionError(
                    f"init checkpoint codec {init_state.get('codec')!r} "
                    f"does not match {codec_name!r}")
            if int(init_state.get("channels", -1)) != codec.channels:
                raise ExecutionError(
                    f"init checkpoint channels {init_state.get('channels')} "
                    f"!= {codec.channels}")
            init_filter = init_state.get("data", {}).get("filter_version")
            if init_filter != FILTER_VERSION:
                raise ExecutionError(
                    f"init checkpoint {init_path} uses filter_version "
                    f"{init_filter!r}; current is {FILTER_VERSION}.  Retrain "
                    f"F0 with the current event filter before fine-tuning.")
            sigma = init_state["sigma"].float()
            logger(f"init from {init_path} (step {init_state.get('step')}); "
                   f"using its sigma")
        else:
            logger(f"computing sigma from {len(sigma_plan)} clips")
            codec.to_accel()
            sigma = channel_std(
                codec, sigma_plan,
                lambda clips, size=size: load_group(clips, stride, size),
                encode_batch=int(train["encode_batch"]),
                frame_batch=int(train["frame_batch"]), size=size)
            codec.to_cpu()
        logger(f"sigma mean {float(sigma.mean()):.4f} "
               f"min {float(sigma.min()):.4f} max {float(sigma.max()):.4f}")

        dev_total = int(data["dev_offset"]) + int(data["dev_clips"])
        dev_plan = make_filtered_plan(
            dev_total, "validation", int(data["eval_seed"]),
            stride, root)[int(data["dev_offset"]):]
        dev_valid = entry_valid_mask(dev_plan,
                                     include_entry=bool(data["include_entry"]))
        logger(f"dev {len(dev_plan)} clips, "
               f"{int((~dev_valid).sum())} supervision positions masked")
        codec.to_accel()
        dev_pixels = load_group(dev_plan, stride, size)
        dev_latents = latent_of(dev_pixels, codec,
                                int(train["encode_batch"]),
                                int(train["frame_batch"]), size)
        del dev_pixels
        codec.to_cpu()
        gc.collect()
        torch.cuda.empty_cache()

        heads = int(model_params["heads"]) or max(1, codec.channels // 64)
        if codec.channels % heads:
            raise ExecutionError(
                f"model.heads={heads} does not divide channels "
                f"{codec.channels}")
        model = Predictor(
            dim=codec.channels, hw=codec.hw, depth=int(model_params["depth"]),
            heads=heads, time_pos=bool(model_params["time_pos"])).to(device)
        if init_state is not None:
            model.load_state_dict(init_state["model"], strict=True)
            logger(f"loaded F0 weights from {init_path}")
        sigma_train = sigma.to(device)
        logger(f"F {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
               f"params, depth {model_params['depth']}, heads {heads}, "
               f"time_pos {bool(model_params['time_pos'])}")
        distance = (DecoderFeatureDistance(codec)
                    if loss_mode in ("pixel_perc", "roundtrip_perc", "mixed")
                    else None)
        beta = float(train["lpips_weight"])
        decode_chunk = int(train["decode_chunk"])

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(train["lr"]),
            weight_decay=float(train["weight_decay"]))
        history: list[dict[str, Any]] = []
        train_plan_hashes: list[str] = []
        global_step = 0
        model.train()

        for epoch in range(epochs):
            plan = epoch_plans[epoch]
            train_plan_hashes.append(plan_digest(plan))
            for group in range(groups_per_epoch):
                group_plan = plan[group * group_clips:(group + 1) * group_clips]
                valid = entry_valid_mask(
                    group_plan, include_entry=bool(data["include_entry"]))
                t0 = time.time()
                codec.to_accel()
                pixels = load_group(group_plan, stride, size)
                latents = latent_of(pixels, codec, int(train["encode_batch"]),
                                    int(train["frame_batch"]), size)
                if loss_mode == "nmse":
                    codec.to_cpu()
                logger(f"epoch {epoch + 1}/{epochs} group "
                       f"{group + 1}/{groups_per_epoch}: {len(group_plan)} "
                       f"clips, {int((~valid).sum())} entry masked, "
                       f"encoded in {time.time() - t0:.1f}s")

                sums = torch.zeros(4, device=device, dtype=torch.float64)
                zero = sums.new_zeros(())
                group_started = time.time()
                for k in range(stage_steps):
                    lr = lr_at(global_step, float(train["lr"]), warmup_steps,
                               total_steps, float(train["min_lr_frac"]))
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    for a in range(accum):
                        start = k * batch + a * micro
                        chunk = latents[start:start + micro].to(
                            device, non_blocking=True)
                        keep = torch.as_tensor(
                            valid[start:start + micro], device=device,
                            dtype=torch.bool)
                        pred = model(chunk[:, :CONTEXT_FRAMES],
                                     return_all=True)[
                            :, SUPERVISE_START - 1:SUPERVISE_END - 1]
                        target = chunk[:, SUPERVISE_START:SUPERVISE_END]
                        nmse_loss = (masked_nmse(pred, target, keep, sigma_train)
                                     if loss_mode in ("nmse", "mixed") else None)
                        nmse_value = (nmse_loss.detach()
                                      if nmse_loss is not None else zero)
                        l1_value = perceptual_value = zero
                        if distance is None:
                            if nmse_loss is None:
                                raise ExecutionError(
                                    f"f_nmse: unsupported loss mode {loss_mode!r}")
                            (nmse_loss / accum).backward()
                        else:
                            target_pixels = _target_pixels(
                                pixels, start, micro, device)
                            l1_value, perceptual_value, pixel_grad = _pixel_terms(
                                codec, distance, pred, target, target_pixels,
                                keep, mode=loss_mode, beta=beta,
                                decode_chunk=decode_chunk)
                            pixel_grad.div_(accum)
                            if nmse_loss is None:
                                pred.backward(pixel_grad)
                            else:
                                torch.autograd.backward(
                                    (pred, nmse_loss / accum), (pixel_grad, None))
                        total_value = nmse_value + (l1_value + beta * perceptual_value)
                        sums.add_(torch.stack((total_value, nmse_value,
                                               l1_value, perceptual_value)))
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(train["grad_clip"]))
                    optimizer.step()
                    global_step += 1
                    if (k + 1) % int(train["log_every"]) == 0 \
                            or k + 1 == stage_steps:
                        loss_avg, nmse_avg, l1_avg, perc_avg = (
                            sums / ((k + 1) * accum)).tolist()
                        logger(f"  train {k + 1:3d}/{stage_steps} "
                               f"loss {loss_avg:.5f} nmse {nmse_avg:.5f} "
                               f"l1 {l1_avg:.5f} perc {perc_avg:.5f} "
                               f"grad {float(grad_norm):.3f} lr {lr:.2e}")
                del latents, pixels
                codec.to_cpu()
                gc.collect()
                torch.cuda.empty_cache()

                if ((group + 1) % int(train["eval_every_groups"]) == 0
                        or group + 1 == groups_per_epoch):
                    metrics = evaluate_latent(
                        model, dev_latents, dev_valid, sigma_train,
                        chunk=int(train["eval_chunk"]), device=device)
                    gpu_peak = (torch.cuda.max_memory_allocated() / 2 ** 30
                                if torch.cuda.is_available() else 0.0)
                    entry = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "group": group + 1,
                        "loss": loss_avg,
                        "train_nmse": nmse_avg,
                        "train_l1": l1_avg,
                        "train_perc": perc_avg,
                        "lr": lr,
                        "gpu_peak_gb": round(gpu_peak, 2),
                        "elapsed_s": round(time.time() - started, 1),
                        "group_s": round(time.time() - group_started, 1),
                        **metrics,
                    }
                    history.append(entry)
                    logger("  eval " + json.dumps(entry))
                    write_json(metrics_path, {
                        "schema_version": 1,
                        "args": params,
                        "arm": arm,
                        "loss_mode": loss_mode,
                        "codec": codec_name,
                        "seed": seed_int,
                        "init_from": str(init_path) if init_path else None,
                        "history": history,
                        "data": {
                            "train_plan_sha256": train_plan_hashes,
                            "clean_plan_sha256": plan_digest(clean_pool),
                            "dev_plan_sha256": plan_digest(dev_plan),
                            "sigma_plan_sha256": plan_digest(sigma_plan),
                            "candidate_pool": candidate_pool,
                            "pool": pool,
                            "stride": stride,
                            "filter_version": FILTER_VERSION,
                        },
                    })
            logger(f"epoch {epoch + 1}/{epochs} done at step {global_step}")

        final = history[-1] if history else {}
        init_step = int(init_state.get("step", 0)) if init_state else 0
        checkpoint = {
            "schema_version": 1,
            "model": model.state_dict(),
            "arm": arm,
            "loss_mode": loss_mode,
            "init_from": str(init_path) if init_path else None,
            "init_step": init_step,
            "codec": codec_name,
            "channels": codec.channels,
            "hw": codec.hw,
            "seed": seed_int,
            "step": global_step,
            "epoch": epochs,
            "sigma": sigma.cpu(),
            "params": params,
            "data": {
                "train_plan_sha256": train_plan_hashes,
                "clean_plan_sha256": plan_digest(clean_pool),
                "dev_plan_sha256": plan_digest(dev_plan),
                "sigma_plan_sha256": plan_digest(sigma_plan),
                "candidate_pool": candidate_pool,
                "pool": pool,
                "stride": stride,
                "filter_version": FILTER_VERSION,
            },
        }
        final_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, final_path)

        metrics = {
            "schema_version": 1,
            "args": params,
            "arm": arm,
            "loss_mode": loss_mode,
            "codec": codec_name,
            "seed": seed_int,
            "init_from": str(init_path) if init_path else None,
            "init_step": init_step,
            "steps": global_step,
            "history": history,
            "final": final,
            "data": checkpoint["data"],
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(metrics_path, metrics)
        record = {
            "schema_version": 1,
            "experiment": ctx.job.experiment,
            "arm": arm,
            "loss_mode": loss_mode,
            "job": ctx.job.key,
            "codec": codec_name,
            "seed": seed_int,
            "steps": global_step,
            "epochs": epochs,
            "batch": batch,
            "stage_steps": stage_steps,
            "init_from": str(init_path) if init_path else None,
            "init_step": init_step,
            "candidate_pool": candidate_pool,
            "pool": pool,
            "data": checkpoint["data"],
            "checkpoint": str(final_path),
            "metrics": str(metrics_path),
            "final": final,
            "elapsed_s": round(time.time() - started, 1),
            "params": params,
        }
        write_json(record_path, record)
        logger(f"wrote {final_path} ({global_step} steps) in "
               f"{time.time() - started:.0f}s")
        return {
            "steps": global_step,
            "final_nmse": final.get("nmse"),
            "final_latent_mse": final.get("latent_mse"),
            "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        logger.close()


__all__ = ["run"]
