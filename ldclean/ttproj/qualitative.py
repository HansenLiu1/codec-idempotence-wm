"""Step 5: qualitative frames and amplified TT-Pixel residual checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from ..data.clevrer import POSITIONS, load_group
from ..eval.rollout import pixel_rollout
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
    CODECS,
    K_MAIN,
    METHODS,
    SEED,
    SIZE,
    STRIDE,
    qualitative_dir,
)
from .projection import project
from .rollout import tt_pixel_rollout

SCENE = 14224
START = 64


def _save_rgb(frame: torch.Tensor, path: Path) -> None:
    array = (frame.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0)
             .numpy() * 255.0).round().astype(np.uint8)
    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)


def _save_gray(array: np.ndarray, path: Path) -> None:
    image = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def run_qualitative(root: Path, *, external: Mapping[str, str] | None = None,
                    device: str = "cuda", codecs: Sequence[str] = CODECS,
                    methods: Sequence[str] = METHODS, seed: int = SEED,
                    force: bool = False) -> dict[str, Any]:
    root = Path(root)
    external = dict(external) if external is not None else resolve_external(root)
    locked = load_locked(root)
    plan, _ = build_formal_plan(root, external)
    matches = [(index, spec) for index, spec in enumerate(plan)
               if spec.scene == SCENE and spec.start == START]
    if not matches:
        matches = [(index, spec) for index, spec in enumerate(plan)
                   if spec.scene == SCENE]
    if not matches:
        raise RuntimeError(f"scene {SCENE} not found in formal validation plan")
    plan_index, spec = matches[0]
    out_dir = qualitative_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    stats: dict[str, Any] = {}

    pixels = load_group([spec], STRIDE, SIZE)
    real = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3)
            .float().div_(255.0))
    real_dev = real.to(device)
    gt = real[0]
    _save_rgb(gt[3], out_dir / "t3_gt.png")
    _save_rgb(gt[4], out_dir / "t4_gt.png")
    _save_rgb(gt[7], out_dir / "t7_gt.png")
    files.extend(["t3_gt.png", "t4_gt.png", "t7_gt.png"])

    # ---- Same-model t=3 and t=7 frames + residuals. ----
    for codec_name in codecs:
        codec = load_codec(codec_name, external, device=device, size=SIZE)
        _state, model, _sigma, _path = load_f0(
            root, codec_name, external, device=device, seed=seed)
        with torch.no_grad():
            z_frames = codec.encode(real_dev[0]).detach().float()
        history = z_frames[:3].unsqueeze(0)
        with torch.no_grad():
            pred3 = model(history).detach().float()
            d0_t3 = codec.decode(pred3).float().clamp(0.0, 1.0)[0]
            _preds_d0, frames_d0, _fb_d0 = pixel_rollout(
                model, codec, history, POSITIONS, decode_chunk=8,
                encode_chunk=8)
        name = f"t3_d0_{codec_name}.png"
        _save_rgb(d0_t3, out_dir / name)
        files.append(name)
        name = f"t7_d0_{codec_name}.png"
        _save_rgb(frames_d0[0, 4], out_dir / name)
        files.append(name)
        stats.setdefault(codec_name, {})

        for method in methods:
            entry = locked[codec_name][method]
            lr = float(entry["lr"])
            steps = int(entry["steps"])
            micro_batch = int(entry["micro_batch"])
            if steps != K_MAIN:
                raise RuntimeError(f"locked steps {steps} != {K_MAIN}")
            out = project(
                codec, pred3, method, lr=lr, steps=steps,
                micro_batch=micro_batch, diagnostics=True)
            tt3 = out.frames[0].detach()
            name = f"t3_{method}_{codec_name}.png"
            _save_rgb(tt3, out_dir / name)
            files.append(name)
            init = out.initial_frames[0].detach()
            diff = (tt3 - init).abs()
            diff_mean = diff.mean(0).cpu().numpy()
            residual_path = f"residual_x10_{method}_{codec_name}.png"
            _save_gray(np.clip(diff_mean * 10.0, 0.0, 1.0),
                       out_dir / residual_path)
            files.append(residual_path)
            stats[codec_name][method] = {
                "raw_abs_diff_mean": float(diff.mean().cpu()),
                "raw_abs_diff_median": float(torch.median(diff).cpu()),
                "raw_abs_diff_max": float(diff.max().cpu()),
                "fraction_pixels_diff_gt_0_02": float(
                    (diff_mean > 0.02).mean()),
                "t3_projection_residual": float(
                    out.residual[0].detach().cpu()),
            }
            _preds, frames_tt, _fb, _res = tt_pixel_rollout(
                model, codec, history, POSITIONS, method=method, lr=lr,
                proj_steps=steps, micro_batch=micro_batch)
            name = f"t7_{method}_{codec_name}.png"
            _save_rgb(frames_tt[0, 4], out_dir / name)
            files.append(name)
        del codec, model, z_frames, history, pred3
        clear_cuda()

    # ---- P1 DINOv2-S -> SigLIP2-L handoff frames at t=4 and t=7. ----
    def giver_t3(giver: str, method: str | None):
        codec_g = load_codec(giver, external, device=device, size=SIZE)
        _st, model_g, _sg, _pg = load_f0(
            root, giver, external, device=device, seed=seed)
        with torch.no_grad():
            z_g = codec_g.encode(real_dev[0]).detach().float()
        history_g = z_g[:3].unsqueeze(0)
        with torch.no_grad():
            pred_g = model_g(history_g).detach().float()
        if method is None:
            x3 = codec_g.decode(pred_g).float().clamp(0.0, 1.0).detach().cpu()
        else:
            entry = locked[giver][method]
            out_g = project(
                codec_g, pred_g, method, lr=float(entry["lr"]),
                steps=int(entry["steps"]),
                micro_batch=int(entry["micro_batch"]), diagnostics=False)
            x3 = out_g.frames.detach().cpu()
        del codec_g, model_g, z_g, history_g, pred_g
        clear_cuda()
        return x3[0]

    def receiver_continue(x3: torch.Tensor) -> torch.Tensor:
        codec_r = load_codec("siglip2l", external, device=device, size=SIZE)
        _st, model_r, _sg, _pg = load_f0(
            root, "siglip2l", external, device=device, seed=seed)
        with torch.no_grad():
            z_r = codec_r.encode(real_dev[0]).detach().float()
            z_cross = codec_r.encode(x3.to(device)[None]).detach().float()
            history = torch.cat(
                [z_r[:3].unsqueeze(0), z_cross.unsqueeze(1)], dim=1)
            _preds, frames, _fb = pixel_rollout(
                model_r, codec_r, history, POSITIONS - 1,
                decode_chunk=8, encode_chunk=8)
        frames = frames[0].detach().cpu()
        del codec_r, model_r, z_r, z_cross, history
        clear_cuda()
        return frames

    def save_p1(prefix: str, frames: torch.Tensor) -> None:
        for idx, t in ((0, 4), (3, 7)):
            name = f"{prefix}_t{t}.png"
            _save_rgb(frames[idx], out_dir / name)
            files.append(name)

    x3_d0 = giver_t3("dinov2s", None)
    frames_d0 = receiver_continue(x3_d0)
    save_p1("p1_dinov2s_to_siglip2l_d0", frames_d0)
    for method in methods:
        x3 = giver_t3("dinov2s", method)
        frames_p1 = receiver_continue(x3)
        save_p1(f"p1_dinov2s_to_siglip2l_{method}", frames_p1)
        stats.setdefault("p1_dinov2s_to_siglip2l", {})[method] = {
            "giver_t3_frame": f"p1_dinov2s_giver_t3_{method}.png",
            "frames": {
                "4": f"p1_dinov2s_to_siglip2l_{method}_t4.png",
                "7": f"p1_dinov2s_to_siglip2l_{method}_t7.png",
            },
        }
        name = f"p1_dinov2s_giver_t3_{method}.png"
        _save_rgb(x3, out_dir / name)
        files.append(name)

    payload = {
        "schema_version": 1,
        "experiment": "ttproj_qualitative",
        "seed": int(seed),
        "scene": int(spec.scene),
        "start": int(spec.start),
        "plan_index": int(plan_index),
        "methods": list(methods),
        "codecs": list(codecs),
        "locked": {
            codec: {method: locked[codec][method] for method in methods}
            for codec in codecs
        },
        "residual_definition": (
            "clip(10 * mean_channel |TT-Pixel(zhat_3) - D0(zhat_3)|, 0, 1) "
            "saved as grayscale PNG; raw absolute differences recorded in "
            "residual_stats"
        ),
        "files": files,
        "residual_stats": stats,
    }
    write_json_file(out_dir / "index.json", payload)
    print(f"wrote {len(files)} qualitative files under {out_dir}", flush=True)
    return payload


__all__ = ["run_qualitative"]
