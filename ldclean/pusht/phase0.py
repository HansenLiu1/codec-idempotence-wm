"""Phase 0: data audit, split/plan locks, D0 audit and segmentation check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..training.decoders import decoder_eval, fixed_point
from ..util import now_iso
from .common import (
    build_codec, clear_cuda, get_action_stats, log, save_json, setup_paths,
)
from .config import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CODECS, DECODER_CLIPS, F0_CLIPS,
    MIN_EPISODE_LEN, SEED, SIGMA_CLIPS, SIZE, SPLIT_SEED, VAL_EPISODES,
)
from .data import PushTData
from .metrics import calibrate_segmentation, encode_clips


def run_phase0(root: Path | str | None = None,
               pusht_root: Path | str | None = None,
               device: str = "cuda") -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    audit_dir = artifacts / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    data = PushTData(pusht_path)
    split = data.build_split()
    plans = data.make_plans(split)
    log(f"split train={split['train_count']} val={split['val_count']} "
        f"ignored={split['ignored_count']} "
        f"split_sha={split['split_sha256'][:12]}")
    log(f"plans f0={len(plans['f0_train'])} "
        f"decoder={len(plans['decoder_train'])} "
        f"sigma={len(plans['sigma'])} val={len(plans['val'])}")

    log("computing action stats from the training episodes")
    action_stats = get_action_stats(data, split, artifacts, recompute=True)
    log(f"action blocks={action_stats['blocks']}")

    log("running action-displacement causal alignment audit")
    causal = data.causal_alignment_report(split["train_episodes"])
    log(f"corr(rel[t], dp[t])={causal['corr_rel_t__dp_t']:.4f} "
        f"corr(rel[t+1], dp[t])={causal['corr_rel_t1__dp_t']:.4f}")

    val_plan = plans["val"]
    val_pixels = data.load_pixels(val_plan)
    log(f"loaded val pixels {val_pixels.shape}")
    pixels8 = val_pixels[:, :8]
    x_cpu = torch.from_numpy(
        np.ascontiguousarray(pixels8.reshape(-1, SIZE, SIZE, 3))
    ).permute(0, 3, 1, 2).contiguous()

    d0_audit: dict[str, Any] = {}
    for codec_name in CODECS:
        log(f"D0 audit {codec_name}")
        codec = build_codec(codec_name, device=device, resolution=SIZE)
        codec.to_accel()
        latents = encode_clips(pixels8, codec)  # [256, 8, C, 16, 16]
        channels = int(codec.channels)
        hw = int(codec.hw)
        z_flat = latents.reshape(-1, channels, hw, hw)
        val = decoder_eval(codec, x_cpu, z_flat, batch=32)
        fixed_z = z_flat[:64 * 8].float().to(codec.device)
        fp = fixed_point(codec, fixed_z, 10, batch=32)
        drift_curve = {str(k): float(v["drift"]) for k, v in fp.items()}
        cos_curve = {str(k): float(v["cos"]) for k, v in fp.items()}
        entry = {
            "codec": codec_name,
            "val_l1": float(val["l1"]),
            "val_psnr": float(val["psnr"]),
            "val_mse": float(val["mse"]),
            "R_z": float(val["idem"]),
            "drift1": float(fp[1]["drift"]),
            "drift10": float(fp[10]["drift"]),
            "cos10": float(fp[10]["cos"]),
            "drift_curve": drift_curve,
            "cos_curve": cos_curve,
            "frames": int(val["frames"]),
            "fixed_clips": 64,
            "gate": {
                "idem_positive": bool(val["idem"] > 0.0),
                "drift10_gt_1": bool(fp[10]["drift"] > 1.0),
                "drift10_gt_drift1": bool(
                    fp[10]["drift"] > fp[1]["drift"]),
            },
        }
        entry["gate"]["pass"] = bool(
            entry["gate"]["idem_positive"]
            and (entry["gate"]["drift10_gt_drift1"]
                 or entry["gate"]["drift10_gt_1"]))
        d0_audit[codec_name] = entry
        log(f"  {codec_name}: l1={entry['val_l1']:.5f} "
            f"psnr={entry['val_psnr']:.2f} R={entry['R_z']:.5f} "
            f"drift10={entry['drift10']:.3f} cos10={entry['cos10']:.3f}")
        codec.to_cpu()
        del codec, latents, z_flat, fixed_z
        clear_cuda()

    log("calibrating segmentation on 16 GT trajectories")
    segmentation = calibrate_segmentation(
        data, val_plan, audit_dir, frame_size=SIZE, n_episodes=16)
    save_json(audit_dir / "segmentation_calibration.json", segmentation)
    log(f"segmentation pass={segmentation['pass']} "
        f"agent_err={segmentation['agent_centroid_err_vs_state_px']['mean']:.2f}px "
        f"block_fit_rms={segmentation['tblock_centroid_err_fitted_vs_state_px'].get('centroid_err_rms_px')}")

    summary = {
        "schema_version": 1,
        "phase": "phase0",
        "created": now_iso(),
        "config": {
            "seed": SEED,
            "split_seed": SPLIT_SEED,
            "val_episodes": VAL_EPISODES,
            "min_episode_len": MIN_EPISODE_LEN,
            "f0_clips": F0_CLIPS,
            "decoder_clips": DECODER_CLIPS,
            "sigma_clips": SIGMA_CLIPS,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "codecs": list(CODECS),
            "size": SIZE,
        },
        "data": data.array_summary(),
        "official_val": data.official_val_summary(),
        "split": {
            "split_seed": split["split_seed"],
            "min_episode_len": split["min_episode_len"],
            "train_count": split["train_count"],
            "val_count": split["val_count"],
            "ignored_count": split["ignored_count"],
            "train_sha256": split["train_sha256"],
            "val_sha256": split["val_sha256"],
            "split_sha256": split["split_sha256"],
            "val_episodes": split["val_episodes"],
        },
        "plans": {
            "counts": {
                "f0_train": len(plans["f0_train"]),
                "decoder_train": len(plans["decoder_train"]),
                "sigma": len(plans["sigma"]),
                "val": len(plans["val"]),
            },
            "hashes": plans["hashes"],
            "val_plan": plans["val"],
        },
        "action_stats": action_stats,
        "causal_alignment": causal,
        "d0_audit": d0_audit,
        "segmentation": segmentation,
        "gates": {
            "d0_audit_pass": {
                codec: d0_audit[codec]["gate"]["pass"] for codec in CODECS
            },
            "segmentation_pass": bool(all(segmentation["pass"].values())),
        },
    }
    save_json(audit_dir / "summary.json", summary)
    log(f"wrote {audit_dir / 'summary.json'}")
    return summary


__all__ = ["run_phase0"]
