"""Phase 1: train the action-conditioned Push-T F0 predictors."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..training.latents import lr_at
from ..util import now_iso
from .common import (
    build_codec, clear_cuda, get_action_stats, get_plans, log, save_json,
    setup_paths,
)
from .config import (
    ACTION_DIM, ACTION_SHUFFLE_SEED, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED,
    CODECS, F0_BATCH, F0_CLIP_SEED, F0_CLIPS, F0_EPOCHS, F0_LR,
    F0_STAGE_STEPS, F0_WARMUP_FRAC, FRAMES, SEED, SIZE,
)
from .data import PushTData, plan_digest
from .metrics import encode_clips, teacher_forced_rows, teacher_forced_summary
from .model import ActionPredictor


def _compact(rows: dict[str, list[Any]]) -> dict[str, float]:
    def arr(key: str) -> np.ndarray:
        return np.asarray(rows[key], dtype=float)
    lmse = arr("latent_mse")
    cmse = arr("copy_latent_mse")
    nmse = arr("nmse")
    return {
        "nmse_mean": float(nmse.mean()),
        "nmse_median": float(np.median(nmse)),
        "latent_mse_mean": float(lmse.mean()),
        "copy_latent_mse_mean": float(cmse.mean()),
        "mse_copy_ratio_median": float(np.median(arr("mse_copy_ratio"))),
        "mse_copy_ratio_of_means": float(
            lmse.mean() / max(float(cmse.mean()), 1e-12)),
        "delta_cos_mean": float(arr("delta_cos").mean()),
        "delta_ratio_median": float(np.median(arr("delta_ratio"))),
        "step_norm_ratio": float(
            arr("pred_delta_norm").mean()
            / max(float(arr("true_delta_norm").mean()), 1e-12)),
    }


def _channel_std(latents: torch.Tensor) -> torch.Tensor:
    values = latents.double()
    mean = values.mean(dim=(0, 1, 3, 4))
    var = (values * values).mean(dim=(0, 1, 3, 4)) - mean * mean
    return var.clamp_min(1e-8).sqrt().float().clamp_min(1e-3)


def train_one_f0(codec_name: str, *, root: Path, artifacts: Path,
                 data: PushTData, split: dict[str, Any],
                 plans: dict[str, Any], action_stats: dict[str, Any],
                 val_pixels: np.ndarray, seed: int = SEED,
                 device: str = "cuda") -> dict[str, Any]:
    started = time.time()
    cv2_threads = 1
    import cv2
    cv2.setNumThreads(cv2_threads)
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    out_dir = artifacts / "f_nmse" / codec_name / f"seed-{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"F0 {codec_name} seed={seed}: building codec")
    codec = build_codec(codec_name, device=device, resolution=SIZE)
    codec.to_accel()
    channels = int(codec.channels)
    hw = int(codec.hw)

    log("computing sigma from 256 train clips")
    sigma_pixels = data.load_pixels(plans["sigma"])
    sigma_latents = encode_clips(sigma_pixels, codec)
    sigma = _channel_std(sigma_latents)
    del sigma_pixels, sigma_latents
    gc.collect()
    log(f"sigma mean={float(sigma.mean()):.4f} "
        f"min={float(sigma.min()):.4f} max={float(sigma.max()):.4f}")

    log("encoding val clips (8 frames)")
    val_latents = encode_clips(val_pixels[:, :8].copy(), codec)  # CPU float32
    codec.to_cpu()
    clear_cuda()

    val_plan = plans["val"]
    val_episodes = [int(item["episode"]) for item in val_plan]
    val_actions_raw = data.macro_actions_raw(val_plan, 7)
    val_actions = data.normalise_actions(val_actions_raw, action_stats)
    sigma_train = sigma.to(device)

    model_params = {
        "depth": 6,
        "heads": 0,
        "time_pos": False,
        "action_dim": ACTION_DIM,
        "time_embedding": "none",
    }
    model = ActionPredictor(
        dim=channels, hw=hw, depth=6, heads=None, action_dim=ACTION_DIM,
        max_frames=13).to(device)
    log(f"ActionPredictor {sum(p.numel() for p in model.parameters())/1e6:.2f}M "
        f"params (width {channels}, hw {hw})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=F0_LR,
                                  weight_decay=0.0)

    pool = len(plans["f0_train"])
    batch = F0_BATCH
    stage_steps = F0_STAGE_STEPS
    epochs = F0_EPOCHS
    steps_per_epoch_raw = pool // batch
    groups_per_epoch = steps_per_epoch_raw // stage_steps
    steps_per_epoch = groups_per_epoch * stage_steps
    total_steps = epochs * steps_per_epoch
    warmup_steps = round(total_steps * F0_WARMUP_FRAC)
    group_clips = batch * stage_steps
    log(f"train pool={pool}, batch={batch}, groups/epoch="
        f"{groups_per_epoch}, steps/epoch={steps_per_epoch}, "
        f"total={total_steps}, warmup={warmup_steps}")

    history: list[dict[str, Any]] = []
    epoch_plan_hashes: list[str] = []
    global_step = 0
    model.train()
    sigma_cpu = sigma.clone()

    for epoch in range(epochs):
        order = np.random.default_rng(F0_CLIP_SEED + epoch).permutation(pool)
        epoch_plan = [plans["f0_train"][int(i)] for i in order]
        epoch_plan_hashes.append(plan_digest(epoch_plan))
        for group in range(groups_per_epoch):
            group_started = time.time()
            group_plan = epoch_plan[group * group_clips:
                                    (group + 1) * group_clips]
            codec.to_accel()
            t0 = time.time()
            pixels = data.load_pixels(group_plan)
            t_dec = time.time() - t0
            t1 = time.time()
            latents = encode_clips(pixels, codec)  # CPU float32
            t_enc = time.time() - t1
            actions_raw = data.macro_actions_raw(group_plan, 7)
            actions = data.normalise_actions(actions_raw, action_stats)
            del pixels, actions_raw
            codec.to_cpu()
            clear_cuda()
            log(f"epoch {epoch+1}/{epochs} group {group+1}/{groups_per_epoch}: "
                f"{len(group_plan)} clips decoded {t_dec:.1f}s encoded "
                f"{t_enc:.1f}s")

            sums = torch.zeros(2, device=device, dtype=torch.float64)
            group_t0 = time.time()
            for k in range(stage_steps):
                lr = lr_at(global_step, F0_LR, warmup_steps, total_steps, 0.0)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                start = k * batch
                chunk = latents[start:start + batch].to(
                    device, non_blocking=True)
                act = actions[start:start + batch].to(
                    device, non_blocking=True)
                pred = model(chunk[:, :7], act, return_all=True)[:, 2:7]
                target = chunk[:, 3:8]
                scale = sigma_train.view(1, 1, -1, 1, 1)
                loss = ((pred - target) / scale).pow(2).mean()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0)
                optimizer.step()
                global_step += 1
                sums[0] += float(loss.detach())
                sums[1] += float(loss.detach())
                if (k + 1) % 10 == 0 or (k + 1) == stage_steps:
                    count = (k // 10 + 1) * 10 if (k + 1) % 10 == 0 \
                        else stage_steps
                    log(f"  train {k+1:2d}/{stage_steps} "
                        f"nmse {float(sums[0] / (k+1)):.5f} "
                        f"grad {float(grad_norm):.3f} lr {lr:.2e}")
                del chunk, act, pred, target, loss
            del latents, actions
            clear_cuda()

            entry_started = time.time()
            val_rows = teacher_forced_rows(
                model, val_latents, val_actions, sigma_cpu,
                episodes=val_episodes, device=device, chunk=16)
            compact = _compact(val_rows)
            gpu_peak = (torch.cuda.max_memory_allocated() / 2 ** 30
                        if torch.cuda.is_available() else 0.0)
            entry = {
                "step": global_step,
                "epoch": epoch + 1,
                "group": group + 1,
                "train_nmse": float(sums[0] / stage_steps),
                "lr": lr,
                "gpu_peak_gb": round(gpu_peak, 2),
                "group_s": round(time.time() - group_started, 1),
                "eval_s": round(time.time() - entry_started, 1),
                "elapsed_s": round(time.time() - started, 1),
                "val": compact,
            }
            history.append(entry)
            log("  eval " + " ".join(
                f"{key}={value:.4f}" if isinstance(value, float) else
                f"{key}={value}" for key, value in compact.items()))
            # Keep partial metrics on disk as a progress journal.
            save_json(out_dir / "metrics.json", {
                "schema_version": 1, "codec": codec_name, "seed": seed,
                "steps": global_step, "history": history,
                "data": {
                    "f0_train_sha256": plans["hashes"]["f0_train_sha256"],
                    "sigma_sha256": plans["hashes"]["sigma_sha256"],
                    "val_sha256": plans["hashes"]["val_sha256"],
                    "split_sha256": split["split_sha256"],
                    "epoch_plan_sha256": epoch_plan_hashes,
                },
                "action_stats": action_stats,
            })

    final = history[-1] if history else {}
    checkpoint = {
        "schema_version": 1,
        "arm": "F0",
        "codec": codec_name,
        "channels": channels,
        "hw": hw,
        "resolution": SIZE,
        "seed": int(seed),
        "step": global_step,
        "epoch": epochs,
        "model": {key: value.detach().cpu()
                  for key, value in model.state_dict().items()},
        "sigma": sigma_cpu,
        "action_mean": torch.tensor(action_stats["action_mean"],
                                    dtype=torch.float32),
        "action_std": torch.tensor(action_stats["action_std"],
                                   dtype=torch.float32),
        "action_stats": action_stats,
        "params": {"model": model_params,
                   "train": {"epochs": epochs, "batch": batch,
                             "stage_steps": stage_steps, "lr": F0_LR,
                             "warmup_steps": warmup_steps,
                             "grad_clip": 1.0, "weight_decay": 0.0}},
        "data": {
            "f0_train_sha256": plans["hashes"]["f0_train_sha256"],
            "sigma_sha256": plans["hashes"]["sigma_sha256"],
            "val_sha256": plans["hashes"]["val_sha256"],
            "split_sha256": split["split_sha256"],
            "epoch_plan_sha256": epoch_plan_hashes,
            "train_clips": pool,
        },
    }
    final_path = out_dir / "final.pt"
    torch.save(checkpoint, final_path)
    log(f"saved {final_path} ({global_step} steps, "
        f"{time.time() - started:.0f}s)")

    # Evaluation + action-sensitivity check (full bootstrap).
    log("evaluating single-step teacher-forced metrics (true actions)")
    true_rows = teacher_forced_rows(
        model, val_latents, val_actions, sigma_cpu,
        episodes=val_episodes, device=device, chunk=16)
    true_summary = teacher_forced_summary(
        true_rows, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    perm = np.random.default_rng(ACTION_SHUFFLE_SEED).permutation(len(val_plan))
    shuffled_actions = val_actions[torch.as_tensor(perm)]
    log("evaluating single-step teacher-forced metrics (shuffled actions)")
    shuf_rows = teacher_forced_rows(
        model, val_latents, shuffled_actions, sigma_cpu,
        episodes=val_episodes, device=device, chunk=16)
    shuf_summary = teacher_forced_summary(
        shuf_rows, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)

    true_nmse_med = true_summary["overall"]["nmse"]["value"]
    shuf_nmse_med = shuf_summary["overall"]["nmse"]["value"]
    true_nmse_mean = true_summary["aggregate"]["nmse_mean"]
    shuf_nmse_mean = shuf_summary["aggregate"]["nmse_mean"]
    drop_median = ((shuf_nmse_med - true_nmse_med) / shuf_nmse_med
                   if shuf_nmse_med else None)
    drop_mean = ((shuf_nmse_mean - true_nmse_mean) / shuf_nmse_mean
                 if shuf_nmse_mean else None)
    ratio_med = true_summary["overall"]["mse_copy_ratio"]["value"]
    ratio_mean = true_summary["aggregate"]["mse_copy_ratio_of_means"]
    gates = {
        "gate1_single_step_accuracy": {
            "mse_copy_ratio_median": ratio_med,
            "mse_copy_ratio_of_means": ratio_mean,
            "lt_1": bool(ratio_med is not None and ratio_med < 1.0),
            "target_lt_0_70": bool(
                ratio_med is not None and ratio_med < 0.70),
        },
        "gate2_action_sensitivity": {
            "true_nmse_median": true_nmse_med,
            "shuffled_nmse_median": shuf_nmse_med,
            "drop_median": drop_median,
            "true_nmse_mean": true_nmse_mean,
            "shuffled_nmse_mean": shuf_nmse_mean,
            "drop_mean": drop_mean,
            "shuffle_seed": ACTION_SHUFFLE_SEED,
            "scheme": "batch-inner permutation of whole action sequences",
            "pass_20pct": bool(
                drop_median is not None and drop_median >= 0.20),
        },
    }
    eval_payload = {
        "schema_version": 1,
        "phase": "phase1",
        "created": now_iso(),
        "codec": codec_name,
        "seed": int(seed),
        "step": global_step,
        "action_field": "rel_actions.pth",
        "action_stats": action_stats,
        "true_actions": true_summary,
        "shuffled_actions": shuf_summary,
        "gates": gates,
        "data": checkpoint["data"],
    }
    save_json(out_dir / "eval_single_step.json", eval_payload)
    metrics = {
        "schema_version": 1,
        "phase": "phase1",
        "codec": codec_name,
        "seed": int(seed),
        "steps": global_step,
        "params": checkpoint["params"],
        "data": checkpoint["data"],
        "action_stats": action_stats,
        "sigma": {
            "mean": float(sigma_cpu.mean()),
            "min": float(sigma_cpu.min()),
            "max": float(sigma_cpu.max()),
        },
        "history": history,
        "final": final,
        "gates": gates,
        "elapsed_s": round(time.time() - started, 1),
    }
    save_json(out_dir / "metrics.json", metrics)
    save_json(out_dir / "run.json", {
        "schema_version": 1, "phase": "phase1", "codec": codec_name,
        "seed": int(seed), "steps": global_step, "elapsed_s": metrics["elapsed_s"],
        "checkpoint": str(final_path),
        "eval_single_step": str(out_dir / "eval_single_step.json"),
        "gates": gates,
    })
    log(f"{codec_name} gate1={gates['gate1_single_step_accuracy']} "
        f"gate2_pass={gates['gate2_action_sensitivity']['pass_20pct']}")
    del model, optimizer, val_latents, val_actions, true_rows, shuf_rows
    codec.to_cpu()
    del codec
    clear_cuda()
    return {"codec": codec_name, "gates": gates, "steps": global_step}


def run_f0(root: Path | str | None = None,
           pusht_root: Path | str | None = None,
           codecs: list[str] | None = None,
           seed: int = SEED, device: str = "cuda") -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    data = PushTData(pusht_path)
    split, plans = get_plans(data, artifacts)
    action_stats = get_action_stats(data, split, artifacts)
    val_pixels = data.load_pixels(plans["val"])
    results: dict[str, Any] = {}
    for codec_name in (codecs or list(CODECS)):
        results[codec_name] = train_one_f0(
            codec_name, root=root_path, artifacts=artifacts, data=data,
            split=split, plans=plans, action_stats=action_stats,
            val_pixels=val_pixels, seed=seed, device=device)
    return results


__all__ = ["run_f0", "train_one_f0"]
