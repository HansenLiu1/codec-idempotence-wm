"""Shared decoder fine-tuning for the D1-D4 experiments.

D1 (``decoder_recon``) trains the decoder with L1 reconstruction only.
D2 (``decoder_idem``) adds ``alpha * ||E(G(z)) - z||^2 / ||z||^2`` while the
encoder stays frozen but differentiable.  D3 (``decoder_perc``) adds frozen
AlexNet LPIPS, and D4 (``decoder_perc_idem``) adds both LPIPS and idempotence.
All arms use the same data plan and optimizer, so the loss is the only
difference between adjacent arms.
"""

from __future__ import annotations

import copy
import gc
import time
from pathlib import Path
from typing import Any

import cv2
import torch

from ..codecs.raev2 import build as build_codec
from ..data.clevrer import (
    FILTER_VERSION,
    ClipSpec,
    load_group,
    make_filtered_plan,
    plan_digest,
)
from ..errors import ExecutionError
from ..runner import RunnerContext
from ..training.decoders import decoder_eval, fixed_point, relative_mse
from ..training.latents import latent_of, lr_at
from ..training.perceptual import AlexNetLPIPS
from ..util import write_json
from .common import merge_params, reject_unknown, resolve_device

KINDS = {
    "decoder_recon": {
        "kind": "recon",
        "final": "decoder.recon.final",
        "metrics": "decoder.recon.metrics",
        "alpha": 0.0,
        "lpips_weight": 0.0,
        "perceptual": "none",
    },
    "decoder_idem": {
        "kind": "idem",
        "final": "decoder.idem.final",
        "metrics": "decoder.idem.metrics",
        "alpha": 1.0,
        "lpips_weight": 0.0,
        "perceptual": "none",
    },
    "decoder_perc": {
        "kind": "perc",
        "final": "decoder.perc.final",
        "metrics": "decoder.perc.metrics",
        "alpha": 0.0,
        "lpips_weight": 0.1,
        "perceptual": "alexnet",
    },
    "decoder_perc_idem": {
        "kind": "perc_idem",
        "final": "decoder.perc_idem.final",
        "metrics": "decoder.perc_idem.metrics",
        "alpha": 1.0,
        "lpips_weight": 0.1,
        "perceptual": "alexnet",
    },
}

DEFAULTS: dict[str, Any] = {
    "data": {
        "train_clips": 1000,
        "val_clips": 256,
        "stride": 4,
        "size": 256,
        "train_seed": 20261127,
        "val_seed": 20261128,
        "encode_batch": 8,
        "frame_batch": 16,
    },
    "train": {
        "epochs": 3,
        "batch": 32,
        "micro_batch": 0,
        "lr": 3e-5,
        "warmup": 50,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "alpha": 0.0,
        "lpips_weight": 0.0,
        "perceptual": "none",
        "device": "cuda",
        "eval_every": 50,
        "eval_batch": 32,
        "log_every": 10,
        "fixed_clips": 64,
        "fixed_steps": 10,
        "max_steps": 0,
    },
}


def params(ctx: RunnerContext, experiment: str) -> dict[str, Any]:
    spec = KINDS[experiment]
    defaults = copy.deepcopy(DEFAULTS)
    defaults["train"]["alpha"] = float(spec["alpha"])
    defaults["train"]["lpips_weight"] = float(spec.get("lpips_weight", 0.0))
    defaults["train"]["perceptual"] = str(spec.get("perceptual", "none"))
    merged = merge_params(defaults, ctx.params)
    reject_unknown(experiment, "data", merged["data"],
                   {"train_clips", "val_clips", "stride", "size",
                    "train_seed", "val_seed", "encode_batch", "frame_batch"})
    reject_unknown(experiment, "train", merged["train"],
                   {"epochs", "batch", "micro_batch", "lr", "warmup",
                    "weight_decay", "grad_clip", "alpha", "lpips_weight",
                    "perceptual", "device", "eval_every", "eval_batch",
                    "log_every", "fixed_clips", "fixed_steps", "max_steps"})
    data = merged["data"]
    train = merged["train"]
    if int(data["size"]) != 256:
        raise ExecutionError(f"{experiment} currently requires size == 256")
    for key in ("train_clips", "val_clips", "encode_batch", "frame_batch"):
        if int(data[key]) <= 0:
            raise ExecutionError(f"{experiment}.data.{key} must be positive")
    for key in ("epochs", "batch", "eval_every", "eval_batch", "log_every"):
        if int(train[key]) <= 0:
            raise ExecutionError(f"{experiment}.train.{key} must be positive")
    micro = int(train["micro_batch"])
    if micro < 0 or (micro and int(train["batch"]) % micro):
        raise ExecutionError(
            f"{experiment}.train.micro_batch must divide batch")
    if float(train["lr"]) <= 0:
        raise ExecutionError(f"{experiment}.train.lr must be positive")
    if int(train["warmup"]) < 0:
        raise ExecutionError(f"{experiment}.train.warmup must be >= 0")
    if float(train["alpha"]) < 0:
        raise ExecutionError(f"{experiment}.train.alpha must be >= 0")
    if float(train["lpips_weight"]) < 0:
        raise ExecutionError(f"{experiment}.train.lpips_weight must be >= 0")
    if str(train["perceptual"]) not in ("none", "alexnet"):
        raise ExecutionError(
            f"{experiment}.train.perceptual must be 'none' or 'alexnet'")
    if float(train["lpips_weight"]) > 0 and str(train["perceptual"]) != "alexnet":
        raise ExecutionError(
            f"{experiment}: lpips_weight > 0 requires perceptual='alexnet'")
    for key, expected in (
            ("alpha", float(spec["alpha"])),
            ("lpips_weight", float(spec.get("lpips_weight", 0.0))),
            ("perceptual", str(spec.get("perceptual", "none")))):
        actual = train[key]
        if key == "perceptual":
            matches = str(actual) == expected
        else:
            matches = float(actual) == expected
        if not matches:
            raise ExecutionError(
                f"{experiment}: {key}={actual!r} does not match the "
                f"declared arm value {expected!r}; use the matching "
                f"experiment id instead of re-labelling a run")
    if int(train["fixed_clips"]) <= 0 or int(train["fixed_steps"]) <= 0:
        raise ExecutionError(
            f"{experiment}.train.fixed_clips/fixed_steps must be positive")
    if int(train["max_steps"]) < 0:
        raise ExecutionError(f"{experiment}.train.max_steps must be >= 0")
    return merged


def _paths(ctx: RunnerContext, experiment: str) -> tuple[Path, Path]:
    spec = KINDS[experiment]
    paths = {item.id: item.path for item in ctx.job.produces}
    for key in ("final", "metrics"):
        if spec[key] not in paths:
            raise ExecutionError(
                f"catalog does not declare {spec[key]}")
    return paths[spec["final"]], paths[spec["metrics"]]


def _load_split(root: Path, clips: int, split: str, seed: int, stride: int,
                size: int, codec, encode_batch: int, frame_batch: int
                ) -> tuple[list[ClipSpec], torch.Tensor, torch.Tensor]:
    plan = make_filtered_plan(clips, split, seed, stride, root)
    pixels = load_group(plan, stride, size)
    latents = latent_of(pixels, codec, encode_batch, frame_batch,
                        size).half()
    x = torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).contiguous()
    del pixels
    return plan, x, latents


def run(ctx: RunnerContext, experiment: str) -> dict[str, Any]:
    spec = KINDS[experiment]
    kind = str(spec["kind"])
    merged = params(ctx, experiment)
    data = merged["data"]
    train = merged["train"]
    codec_name = ctx.job.selector.get("codec")
    if not codec_name:
        raise ExecutionError(f"{experiment} requires a codec selector")
    seed = ctx.job.seed
    if seed is None:
        raise ExecutionError(f"{experiment} requires a seed selector")
    final_path, metrics_path = _paths(ctx, experiment)

    root = Path(ctx.config.external["clevrer_root"])
    stride = int(data["stride"])
    size = int(data["size"])
    device = resolve_device(experiment, train)
    started = time.time()
    cv2.setNumThreads(1)
    torch.manual_seed(int(seed))

    try:
        codec = build_codec(codec_name, ctx.config.external, device=device,
                            resolution=size)
        codec.model.requires_grad_(False)
        decoder = codec.model.decoder
        decoder.requires_grad_(True)
        decoder.train()

        lpips_weight = float(train["lpips_weight"])
        lpips = None
        if lpips_weight > 0:
            weights = ctx.asset_path("perceptual.alexnet")
            if weights is None:
                raise ExecutionError(
                    f"{experiment}: perceptual.alexnet asset is not resolved")
            lpips = AlexNetLPIPS(weights, device=device)

        print(f"{experiment} {codec_name} seed {seed}: loading train "
              f"{data['train_clips']} clips", flush=True)
        train_plan, train_x, train_z = _load_split(
            root, int(data["train_clips"]), "train",
            int(data["train_seed"]), stride, size, codec,
            int(data["encode_batch"]), int(data["frame_batch"]))
        print(f"  train loaded: {len(train_x) * 8} frames, "
              f"{time.time() - started:.0f}s", flush=True)
        print(f"  loading val {data['val_clips']} clips", flush=True)
        val_plan, val_x, val_z = _load_split(
            root, int(data["val_clips"]), "validation",
            int(data["val_seed"]), stride, size, codec,
            int(data["encode_batch"]), int(data["frame_batch"]))
        print(f"  val loaded: {len(val_x) * 8} frames, "
              f"{time.time() - started:.0f}s", flush=True)

        channels = codec.channels
        hw = codec.hw
        train_x = train_x.reshape(-1, 3, size, size)
        train_z = train_z.reshape(-1, channels, hw, hw)
        val_x = val_x.reshape(-1, 3, size, size)
        val_z_clips = val_z
        val_z = val_z.reshape(-1, channels, hw, hw)
        fixed_clips = int(train["fixed_clips"])
        fixed_z = val_z_clips[:fixed_clips].reshape(
            -1, channels, hw, hw).float().to(device)
        del val_z_clips
        gc.collect()
        torch.cuda.empty_cache()

        batch = int(train["batch"])
        micro = int(train["micro_batch"]) or batch
        accum = batch // micro
        steps_per_epoch = len(train_x) // batch
        if steps_per_epoch == 0:
            raise ExecutionError(
                f"{experiment}: train batch larger than the frame count")
        total = int(train["epochs"]) * steps_per_epoch
        if int(train["max_steps"]):
            total = min(total, int(train["max_steps"]))
        parameters = [p for p in decoder.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=float(train["lr"]),
            weight_decay=float(train["weight_decay"]))
        alpha = float(train["alpha"])
        history: list[dict[str, Any]] = []
        final_metrics: dict[str, Any] | None = None
        step = 0
        print(f"  train {len(train_x)} frames, {total} steps "
              f"(alpha={alpha:g}, lpips={lpips_weight:g})", flush=True)

        for epoch in range(int(train["epochs"])):
            order = torch.randperm(
                len(train_x),
                generator=torch.Generator().manual_seed(int(seed) + epoch))
            for k in range(steps_per_epoch):
                if step >= total:
                    break
                ids = order[k * batch:(k + 1) * batch]
                lr = lr_at(step, float(train["lr"]), int(train["warmup"]),
                           total, 0.0)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss_sum = l1_sum = idem_sum = lpips_sum = 0.0
                for a in range(accum):
                    sub_ids = ids[a * micro:(a + 1) * micro]
                    xb = train_x[sub_ids].to(device).float().div_(255.0)
                    zb = train_z[sub_ids].to(device).float()
                    image = codec.decode(zb).float().clamp(0.0, 1.0)
                    l1 = (image - xb).abs().mean()
                    loss = l1
                    idem_value = 0.0
                    lpips_value = 0.0
                    if lpips_weight > 0:
                        lpips_term = lpips(image, xb)
                        loss = loss + lpips_weight * lpips_term
                        lpips_value = float(lpips_term.detach())
                    if alpha > 0:
                        again = codec.encode_grad(image)
                        idem = relative_mse(again, zb)
                        loss = loss + alpha * idem
                        idem_value = float(idem.detach())
                    (loss / accum).backward()
                    loss_sum += float(loss.detach()) / accum
                    l1_sum += float(l1.detach()) / accum
                    idem_sum += idem_value / accum
                    lpips_sum += lpips_value / accum
                grad = torch.nn.utils.clip_grad_norm_(
                    parameters, float(train["grad_clip"]))
                optimizer.step()
                step += 1
                if step % int(train["log_every"]) == 0 or step == 1:
                    print(f"  step {step}/{total} loss={loss_sum:.5f} "
                          f"l1={l1_sum:.5f} idem={idem_sum:.5f} "
                          f"lpips={lpips_sum:.5f} "
                          f"lr={lr:.2e} grad={float(grad):.3f} "
                          f"{time.time() - started:.0f}s", flush=True)
                if step % int(train["eval_every"]) == 0 or step == total:
                    val = decoder_eval(
                        codec, val_x, val_z, batch=int(train["eval_batch"]),
                        lpips=lpips)
                    fp = fixed_point(
                        codec, fixed_z, int(train["fixed_steps"]),
                        batch=int(train["eval_batch"]))
                    entry = {
                        "step": step,
                        "epoch": epoch,
                        "train": {
                            "loss": loss_sum,
                            "l1": l1_sum,
                            "idem": idem_sum,
                            "lpips": lpips_sum,
                            "lr": lr,
                            "grad": float(grad),
                        },
                        "val": val,
                        "drift1": fp[1]["drift"],
                        "drift5": fp[min(5, len(fp))]["drift"],
                        "drift10": fp[min(10, len(fp))]["drift"],
                        "cos10": fp[min(10, len(fp))]["cos"],
                        "elapsed": round(time.time() - started, 1),
                    }
                    history.append(entry)
                    final_metrics = entry
                    print(f"  VAL step {step}: l1={val['l1']:.5f} "
                          f"psnr={val['psnr']:.2f} idem={val['idem']:.5f} "
                          f"lpips={val['lpips']:.4f} "
                          f"drift10={entry['drift10']:.3f} "
                          f"cos10={entry['cos10']:.3f}", flush=True)

        if final_metrics is None:
            raise ExecutionError(
                f"{experiment}: training finished without an evaluation")
        state = {
            "kind": kind,
            "experiment": experiment,
            "decoder": {
                key: (value.half() if value.is_floating_point() else value)
                for key, value in decoder.state_dict().items()
            },
            "codec": codec_name,
            "seed": int(seed),
            "step": step,
            "channels": channels,
            "hw": hw,
            "resolution": size,
            "lpips_weight": lpips_weight,
            "perceptual": str(train["perceptual"]),
            "filter_version": FILTER_VERSION,
            "params": merged,
            "history": history,
        }
        final_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, final_path)
        metrics = {
            "schema_version": 1,
            "experiment": experiment,
            "kind": kind,
            "job": ctx.job.key,
            "codec": codec_name,
            "seed": int(seed),
            "params": merged,
            "data": {
                "train_clips": len(train_plan),
                "val_clips": len(val_plan),
                "train_frames": len(train_x),
                "val_frames": len(val_x),
                "stride": stride,
                "size": size,
                "train_plan_sha256": plan_digest(train_plan),
                "val_plan_sha256": plan_digest(val_plan),
                "alpha": alpha,
                "lpips_weight": lpips_weight,
                "perceptual": str(train["perceptual"]),
                "filter_version": FILTER_VERSION,
            },
            "history": history,
            "final": final_metrics,
            "elapsed_s": round(time.time() - started, 1),
        }
        write_json(metrics_path, metrics)
        print(f"wrote {final_path} and {metrics_path} in "
              f"{time.time() - started:.0f}s", flush=True)
        return {
            "val_l1": final_metrics["val"]["l1"],
            "val_psnr": final_metrics["val"]["psnr"],
            "val_idem": final_metrics["val"]["idem"],
            "val_lpips": final_metrics["val"]["lpips"],
            "elapsed_s": metrics["elapsed_s"],
        }
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["KINDS", "run"]
