"""Phase 2: equal-budget Push-T decoder arms D1 (L1) and D2 (L1 + R)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ..training.decoders import decoder_eval, fixed_point, relative_mse
from ..training.latents import lr_at
from ..util import now_iso
from .common import (
    base_decoder_state, build_codec, clear_cuda, get_plans, log, save_json,
    set_decoder_state, setup_paths,
)
from .config import (
    CODECS, DECODER_BATCH, DECODER_CLIP_SEED, DECODER_CLIPS, DECODER_EPOCHS,
    DECODER_GRAD_CLIP, DECODER_LR, DECODER_WARMUP, DECODER_WD, SEED, SIZE,
)
from .data import PushTData
from .metrics import encode_clips

ARMS = {
    "decoder_recon": {"kind": "recon", "alpha": 0.0, "arm": "D1"},
    "decoder_idem": {"kind": "idem", "alpha": 1.0, "arm": "D2"},
}


def _arm_micro(codec_name: str) -> int:
    return 32 if codec_name == "dinov2s" else 16


def train_decoders_one_codec(codec_name: str, *, artifacts: Path,
                             data: PushTData, plans: dict[str, Any],
                             split: dict[str, Any], val_pixels: np.ndarray,
                             seed: int = SEED, device: str = "cuda"
                             ) -> dict[str, Any]:
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    codec = build_codec(codec_name, device=device, resolution=SIZE)
    codec.to_accel()
    channels = int(codec.channels)
    hw = int(codec.hw)
    base_state = base_decoder_state(codec)

    log(f"decoder {codec_name}: loading train "
        f"{len(plans['decoder_train'])} clips")
    train_pixels = data.load_pixels(plans["decoder_train"])
    train_z_clips = encode_clips(train_pixels, codec)
    train_x = torch.from_numpy(
        np.ascontiguousarray(
            train_pixels.reshape(-1, SIZE, SIZE, 3))
    ).permute(0, 3, 1, 2).contiguous()
    train_z = train_z_clips.reshape(-1, channels, hw, hw).half()
    del train_pixels, train_z_clips
    log(f"  train frames={len(train_x)} ({time.time():.0f})")

    val8 = np.ascontiguousarray(val_pixels[:, :8]).reshape(
        -1, SIZE, SIZE, 3)
    val_x = torch.from_numpy(np.ascontiguousarray(val8)).permute(
        0, 3, 1, 2).contiguous()
    val_z = encode_clips(val_pixels[:, :8].copy(), codec).reshape(
        -1, channels, hw, hw).half()
    fixed_z = val_z[:64 * 8].float().to(device)
    del val8
    clear_cuda()

    results: dict[str, Any] = {}
    for experiment, spec in ARMS.items():
        alpha = float(spec["alpha"])
        arm = str(spec["arm"])
        out_dir = artifacts / experiment / codec_name / f"seed-{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        set_decoder_state(codec, base_state)
        decoder = codec.model.decoder
        codec.model.requires_grad_(False)
        decoder.requires_grad_(True)
        decoder.train()
        params = [p for p in decoder.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=DECODER_LR, weight_decay=DECODER_WD)
        batch = DECODER_BATCH
        micro = _arm_micro(codec_name)
        accum = batch // micro
        steps_per_epoch = len(train_x) // batch
        total = DECODER_EPOCHS * steps_per_epoch
        history: list[dict[str, Any]] = []
        final_metrics: dict[str, Any] | None = None
        step = 0
        log(f"  {experiment} ({arm}) alpha={alpha:g} micro={micro} "
            f"total={total} steps")
        for epoch in range(DECODER_EPOCHS):
            order = torch.randperm(
                len(train_x),
                generator=torch.Generator().manual_seed(int(seed) + epoch))
            for k in range(steps_per_epoch):
                if step >= total:
                    break
                ids = order[k * batch:(k + 1) * batch]
                lr = lr_at(step, DECODER_LR, DECODER_WARMUP, total, 0.0)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss_sum = l1_sum = idem_sum = 0.0
                for a in range(accum):
                    sub_ids = ids[a * micro:(a + 1) * micro]
                    xb = train_x[sub_ids].to(device).float().div_(255.0)
                    zb = train_z[sub_ids].to(device).float()
                    image = codec.decode(zb).float().clamp(0.0, 1.0)
                    l1 = (image - xb).abs().mean()
                    loss = l1
                    idem_value = 0.0
                    if alpha > 0:
                        again = codec.encode_grad(image)
                        idem = relative_mse(again, zb)
                        loss = loss + alpha * idem
                        idem_value = float(idem.detach())
                    (loss / accum).backward()
                    loss_sum += float(loss.detach()) / accum
                    l1_sum += float(l1.detach()) / accum
                    idem_sum += idem_value / accum
                    del xb, zb, image, loss
                grad = torch.nn.utils.clip_grad_norm_(
                    params, DECODER_GRAD_CLIP)
                optimizer.step()
                step += 1
                if step % 10 == 0 or step == 1:
                    log(f"    step {step}/{total} loss={loss_sum:.5f} "
                        f"l1={l1_sum:.5f} idem={idem_sum:.5f} "
                        f"lr={lr:.2e} grad={float(grad):.3f}")
                if step % 50 == 0 or step == total:
                    val = decoder_eval(
                        codec, val_x, val_z, batch=32)
                    fp = fixed_point(codec, fixed_z, 10, batch=32)
                    entry = {
                        "step": step,
                        "epoch": epoch + 1,
                        "train": {"loss": loss_sum, "l1": l1_sum,
                                  "idem": idem_sum, "lr": lr,
                                  "grad": float(grad)},
                        "val": {k: float(v) for k, v in val.items()},
                        "drift1": float(fp[1]["drift"]),
                        "drift5": float(fp[5]["drift"]),
                        "drift10": float(fp[10]["drift"]),
                        "cos10": float(fp[10]["cos"]),
                        "elapsed": round(time.time() - started, 1),
                    }
                    history.append(entry)
                    final_metrics = entry
                    log(f"    VAL step {step}: l1={val['l1']:.5f} "
                        f"psnr={val['psnr']:.2f} idem={val['idem']:.5f} "
                        f"drift10={entry['drift10']:.3f} "
                        f"cos10={entry['cos10']:.3f}")
        if final_metrics is None:
            raise RuntimeError(f"{experiment}: no evaluation completed")
        state = {
            "schema_version": 1,
            "kind": str(spec["kind"]),
            "arm": arm,
            "experiment": experiment,
            "codec": codec_name,
            "seed": int(seed),
            "step": int(step),
            "channels": channels,
            "hw": hw,
            "resolution": SIZE,
            "alpha": alpha,
            "decoder": {
                key: (value.detach().cpu().half()
                      if value.is_floating_point() else value.detach().cpu())
                for key, value in decoder.state_dict().items()
            },
            "params": {"epochs": DECODER_EPOCHS, "batch": batch,
                       "micro": micro, "lr": DECODER_LR,
                       "warmup": DECODER_WARMUP, "weight_decay": DECODER_WD,
                       "grad_clip": DECODER_GRAD_CLIP, "alpha": alpha},
            "data": {
                "decoder_train_sha256": plans["hashes"]["decoder_train_sha256"],
                "val_sha256": plans["hashes"]["val_sha256"],
                "split_sha256": split["split_sha256"],
                "train_clips": DECODER_CLIPS,
                "val_clips": 256,
            },
        }
        torch.save(state, out_dir / "final.pt")
        metrics = {
            "schema_version": 1,
            "phase": "phase2",
            "created": now_iso(),
            "experiment": experiment,
            "arm": arm,
            "kind": str(spec["kind"]),
            "codec": codec_name,
            "seed": int(seed),
            "steps": int(step),
            "params": state["params"],
            "data": state["data"],
            "history": history,
            "final": final_metrics,
            "elapsed_s": round(time.time() - started, 1),
        }
        save_json(out_dir / "metrics.json", metrics)
        log(f"  saved {experiment} {codec_name}: "
            f"val L1={final_metrics['val']['l1']:.5f} "
            f"PSNR={final_metrics['val']['psnr']:.2f} "
            f"R={final_metrics['val']['idem']:.5f} "
            f"drift10={final_metrics['drift10']:.3f} "
            f"cos10={final_metrics['cos10']:.3f}")
        results[experiment] = {
            "val": final_metrics["val"],
            "drift10": final_metrics["drift10"],
            "cos10": final_metrics["cos10"],
            "steps": step,
        }
        del optimizer
        decoder.requires_grad_(False)
        set_decoder_state(codec, base_state)
        clear_cuda()
    codec.to_cpu()
    del codec, base_state, train_x, train_z, val_x, val_z, fixed_z
    clear_cuda()
    return results


def run_decoders(root: Path | str | None = None,
                 pusht_root: Path | str | None = None,
                 codecs: list[str] | None = None,
                 seed: int = SEED, device: str = "cuda") -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    data = PushTData(pusht_path)
    split, plans = get_plans(data, artifacts)
    val_pixels = data.load_pixels(plans["val"])
    results: dict[str, Any] = {}
    for codec_name in (codecs or list(CODECS)):
        results[codec_name] = train_decoders_one_codec(
            codec_name, artifacts=artifacts, data=data, plans=plans,
            split=split, val_pixels=val_pixels, seed=seed, device=device)
    return results


__all__ = ["run_decoders", "train_decoders_one_codec"]
