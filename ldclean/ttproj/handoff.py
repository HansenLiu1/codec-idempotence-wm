"""Step 4: zero-shot cross-encoder P1 handoff with TT projection givers.

The receiver always continues with its untouched original decoder D0.  Only
the giver's single t=3 handoff frame changes: it is produced by TT-Pixel or
TT-Latent from the giver's own predictor output.  The cached giver frames are
reused across all receivers, and each receiver's self condition is computed
once per codec and reused across givers.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..data.clevrer import POSITIONS, load_group, plan_digest
from ..eval.kinematics import position_kinematics
from ..eval.rollout import pixel_rollout, summarize
from ..experiments.handoff import (
    _collect_rows,
    _compare,
    _encode_images,
    _new_rows,
    _paired_compare,
    _subset_rows,
)
from ..models.predictor import CONTEXT_FRAMES, SUPERVISE_START
from ..training.latents import latent_of
from .common import (
    build_formal_plan,
    clear_cuda,
    load_codec,
    load_f0,
    load_locked,
    read_json,
    resolve_external,
    write_json_file,
)
from .config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CODECS,
    HANDOFF_METHODS,
    K_MAIN,
    METHODS,
    POSITIONS as POSITION_COUNT,
    SEED,
    SIZE,
    STRIDE,
    handoff_method_summary_path,
    handoff_metrics_path,
    handoff_pair_dir,
    ttproj_artifacts,
)
from .projection import project


def _value(payload: Any) -> float | None:
    if isinstance(payload, Mapping):
        value = payload.get("value")
        return float(value) if value is not None else None
    return None


def _baseline_tolerance(key: str, formal_value: float) -> float:
    """Per-key tolerance against recomputed-formal GPU numerical drift.

    The self condition is recomputed from the same code path as formal P1[D0],
    but non-deterministic GPU kernels over five autoregressive steps produce
    tiny drift (observed: PSNR ~5e-3 dB, latent MSE ~3e-4, feedback_cos ~3e-4).
    These tolerances accept that drift while still catching a wrong decoder or
    a wrong self-rollout protocol.
    """
    if key == "psnr":
        return max(0.1, 0.005 * abs(formal_value))
    if key == "feedback_cos":
        return 5e-3
    return max(5e-3, 0.02 * abs(formal_value))


def _self_baseline_check(root: Path, receiver: str,
                         self_summary: Mapping[str, Any],
                         self_matched: Mapping[str, Any], *,
                         seed: int) -> dict[str, Any]:
    path = (root / "artifacts" / "handoff" / "p1_old"
            / f"{receiver}__to__{receiver}" / f"seed-{seed}" / "metrics.json")
    if not path.is_file():
        return {"available": False, "path": str(path)}
    formal = read_json(path)
    keys = ("latent_mse", "copy_latent_mse", "nmse", "l1", "psnr",
            "feedback_latent_mse", "feedback_ratio", "feedback_cos")
    sections = (
        ("self.full", self_summary["overall"],
         formal["conditions"]["self"]["summary"]["overall"]),
        ("self.matched", self_matched["overall"],
         formal["conditions"]["self"]["matched"]["overall"]),
    )
    expected = len(keys) * len(sections)
    max_abs = 0.0
    max_rel = 0.0
    checked = 0
    failures: list[dict[str, Any]] = []
    for section, ours, theirs in sections:
        for key in keys:
            a = _value(ours.get(key))
            b = _value(theirs.get(key))
            if (a is None or b is None
                    or not math.isfinite(float(a))
                    or not math.isfinite(float(b))):
                failures.append({
                    "section": section, "key": key,
                    "ours": a, "formal": b,
                    "reason": "missing_or_non_finite",
                })
                continue
            diff = abs(a - b)
            rel = diff / max(abs(b), 1e-12)
            tolerance = _baseline_tolerance(key, b)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)
            checked += 1
            if diff > tolerance:
                failures.append({
                    "section": section, "key": key,
                    "ours": a, "formal": b,
                    "abs_diff": diff, "rel_diff": rel,
                    "tolerance": tolerance,
                    "reason": "tolerance_exceeded",
                })
    passed = bool(checked == expected and not failures)
    result = {
        "available": True,
        "path": str(path),
        "keys_expected": expected,
        "keys_checked": checked,
        "max_abs_diff": float(max_abs),
        "max_rel_diff": float(max_rel),
        "pass": passed,
        "failures": failures[:20],
    }
    if not passed:
        raise RuntimeError(
            f"TT self condition for receiver {receiver} differs from formal "
            f"P1[D0] self baseline: keys_checked={checked}/{expected}, "
            f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, "
            f"failures={failures[:5]}")
    return result


def run_handoff(root: Path, *, external: Mapping[str, str] | None = None,
                device: str = "cuda", methods: Sequence[str] = METHODS,
                givers: Sequence[str] = CODECS,
                receivers: Sequence[str] = CODECS,
                batch: int = 16, micro_batch_override: int = 0,
                encode_batch: int = 8, frame_batch: int = 32,
                decode_chunk: int = 8,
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
            .float().div_(255.0)).half()
    eval_params = {
        "radius": 24,
        "margin": 6,
        "threshold": 0.08,
        "min_area": 40,
        "bootstrap_draws": int(bootstrap_draws),
        "bootstrap_seed": int(bootstrap_seed),
    }
    prefix = 1
    positions = range(prefix, POSITION_COUNT)
    draws = int(bootstrap_draws)
    boot_seed = int(bootstrap_seed)
    written: list[str] = []
    methods = list(methods)
    givers = list(givers)
    receivers = list(receivers)
    for method in methods:
        if method not in HANDOFF_METHODS:
            raise ValueError(f"unknown method {method!r}")

    requested_pairs = [(giver, receiver) for giver in givers
                       for receiver in receivers]
    active_methods: list[str] = []
    for method in methods:
        if not force and all(
                handoff_metrics_path(root, method, g, r, seed).is_file()
                for g, r in requested_pairs):
            print(f"skip existing method {method}", flush=True)
            continue
        active_methods.append(method)
    if not active_methods:
        return {"written": written}

    # ---- Cache one projected t=3 frame per (method, giver) clip (256). ----
    giver_frames: dict[tuple[str, str], torch.Tensor] = {}
    giver_meta: dict[str, dict[str, Any]] = {
        method: {} for method in active_methods
    }
    giver_f_paths: dict[str, Path] = {}
    for method in active_methods:
        for giver in givers:
            started_giver = time.time()
            codec_g = load_codec(giver, external, device=device, size=SIZE)
            state_g, model_g, sigma_g, path_g = load_f0(
                root, giver, external, device=device, seed=seed)
            giver_f_paths[giver] = path_g
            lr = float(locked[giver][method]["lr"])
            proj_steps = int(locked[giver][method]["steps"])
            micro_batch = int(locked[giver][method]["micro_batch"])
            if proj_steps != K_MAIN:
                raise RuntimeError(
                    f"locked steps {proj_steps} != main budget K={K_MAIN}")
            z_giver = latent_of(pixels, codec_g, encode_batch, frame_batch,
                                SIZE)
            x_giver = torch.empty(
                (len(plan), prefix, 3, SIZE, SIZE), dtype=torch.float16)
            residuals: list[torch.Tensor] = []
            for start in range(0, len(plan), int(batch)):
                stop = min(len(plan), start + int(batch))
                history = z_giver[start:stop, :SUPERVISE_START].to(device)
                with torch.no_grad():
                    pred = model_g(history).detach().float()
                out = project(
                    codec_g, pred, method, lr=lr, steps=proj_steps,
                    micro_batch=micro_batch, diagnostics=False)
                x_giver[start:stop] = out.frames.detach().cpu().half()[:, None]
                residuals.append(out.residual.detach().cpu())
            residual_tensor = torch.cat(residuals)
            giver_frames[(method, giver)] = x_giver
            giver_meta[method][giver] = {
                "lr": lr,
                "steps": proj_steps,
                "micro_batch": micro_batch,
                "giver_f_step": int(state_g.get("step", 0)),
                "t3_projection_residual_median": float(
                    torch.median(residual_tensor)),
                "t3_projection_residual_mean": float(
                    residual_tensor.mean()),
                "elapsed_s": round(time.time() - started_giver, 1),
            }
            print(f"handoff {method} giver {giver}: 256 t=3 frames "
                  f"in {time.time() - started_giver:.0f}s, residual median "
                  f"{giver_meta[method][giver]['t3_projection_residual_median']:.5f}",
                  flush=True)
            del codec_g, model_g, z_giver, residuals, residual_tensor
            clear_cuda()

    # ---- Each receiver: compute the self condition once, then reuse it
    # across all methods and givers. ----
    for receiver in receivers:
        needed = any(
            force or any(
                not handoff_metrics_path(root, method, giver, receiver,
                                         seed).is_file()
                for giver in givers)
            for method in active_methods)
        if not needed:
            print(f"  skip receiver {receiver}: all requested pairs exist",
                  flush=True)
            continue
        receiver_started = time.time()
        codec_r = load_codec(receiver, external, device=device, size=SIZE)
        state_r, model_r, sigma_r, path_r = load_f0(
            root, receiver, external, device=device, seed=seed)
        channels = codec_r.channels
        hw = codec_r.hw
        z_receiver = latent_of(pixels, codec_r, encode_batch, frame_batch,
                               SIZE)
        self_rows = _new_rows()
        self_frames = torch.empty(
            (len(plan), POSITION_COUNT, 3, SIZE, SIZE),
            dtype=torch.float16)
        for start in range(0, len(plan), int(batch)):
            stop = min(len(plan), start + int(batch))
            history_self = z_receiver[
                start:stop, :SUPERVISE_START].to(device)
            preds_self, frames_self, feedback_self = pixel_rollout(
                model_r, codec_r, history_self, POSITION_COUNT,
                decode_chunk=int(decode_chunk),
                encode_chunk=int(encode_batch))
            previous_self = torch.cat([
                z_receiver[start:stop,
                           SUPERVISE_START - 1:SUPERVISE_START],
                feedback_self[:, :-1],
            ], dim=1)
            _collect_rows(
                self_rows, preds=preds_self, feedback=feedback_self,
                previous=previous_self, frames=frames_self,
                latents=z_receiver, real=real, valid=valid,
                scenes=scenes, clip_start=start, sigma=sigma_r,
                offset=0, start_p=0)
            self_frames[start:stop] = frames_self
            print(f"  self {receiver} {stop}/{len(plan)}  "
                  f"{time.time() - receiver_started:.0f}s", flush=True)
        self_summary = summarize(
            self_rows, POSITION_COUNT, draws=draws, seed=boot_seed)
        self_matched = summarize(
            _subset_rows(self_rows, prefix), POSITION_COUNT,
            draws=draws, seed=boot_seed)
        self_kinematics = position_kinematics(
            self_frames, real, scenes, eval_params, device)
        baseline = _self_baseline_check(
            root, receiver, self_summary, self_matched, seed=seed)
        print(f"  self baseline {receiver}: pass={baseline.get('pass')} "
              f"max_abs={baseline.get('max_abs_diff', 0):.2e} "
              f"max_rel={baseline.get('max_rel_diff', 0):.2e}",
              flush=True)

        for method in active_methods:
            hd_method = HANDOFF_METHODS[method]
            for giver in givers:
                pair_started = time.time()
                output = handoff_metrics_path(
                    root, method, giver, receiver, seed)
                if output.is_file() and not force:
                    print(f"  skip existing {output}", flush=True)
                    continue
                x_giver = giver_frames[(method, giver)]
                z_cross = _encode_images(
                    codec_r, x_giver.flatten(0, 1),
                    int(encode_batch)).reshape(
                        len(plan), prefix, channels, hw, hw)
                cross_rows = _new_rows()
                cross_frames = torch.empty(
                    (len(plan), POSITION_COUNT, 3, SIZE, SIZE),
                    dtype=torch.float16)
                cross_frames[:, :prefix] = x_giver
                for start in range(0, len(plan), int(batch)):
                    stop = min(len(plan), start + int(batch))
                    history = torch.cat([
                        z_receiver[start:stop, :SUPERVISE_START],
                        z_cross[start:stop],
                    ], dim=1)[:, -CONTEXT_FRAMES:]
                    preds_cross, frames_cross, feedback_cross = pixel_rollout(
                        model_r, codec_r, history.to(device),
                        POSITION_COUNT - prefix,
                        decode_chunk=int(decode_chunk),
                        encode_chunk=int(encode_batch))
                    previous_cross = torch.cat([
                        z_cross[start:stop, prefix - 1:prefix],
                        feedback_cross[:, :-1],
                    ], dim=1)
                    _collect_rows(
                        cross_rows, preds=preds_cross,
                        feedback=feedback_cross, previous=previous_cross,
                        frames=frames_cross, latents=z_receiver, real=real,
                        valid=valid, scenes=scenes, clip_start=start,
                        sigma=sigma_r, offset=prefix, start_p=prefix)
                    cross_frames[start:stop, prefix:] = frames_cross
                cross_summary = summarize(
                    cross_rows, POSITION_COUNT, draws=draws, seed=boot_seed)
                cross_kinematics = position_kinematics(
                    cross_frames, real, scenes, eval_params, device)
                comparison = _compare(cross_summary, self_matched, positions)
                paired = _paired_compare(
                    cross_rows, self_rows, positions, draws=draws,
                    seed=boot_seed)
                giver_meta_entry = giver_meta[method][giver]
                metrics = {
                    "schema_version": 1,
                    "experiment": hd_method,
                    "protocol": "P1",
                    "decoder_arm": method,
                    "job": (f"{hd_method}[giver={giver},receiver={receiver},"
                            f"seed={seed}]"),
                    "giver": giver,
                    "receiver": receiver,
                    "seed": int(seed),
                    "checkpoints": {
                        "giver_f": str(giver_f_paths[giver]),
                        "receiver_f": str(path_r),
                        "giver_f_step": int(
                            giver_meta_entry["giver_f_step"]),
                        "receiver_f_step": int(state_r.get("step", 0)),
                        "giver_decoder": (
                            f"{method}(lr={giver_meta_entry['lr']:g},"
                            f"K={giver_meta_entry['steps']},"
                            f"init=original_D0)"
                        ),
                        "receiver_decoder": "original_D0",
                        "giver_decoder_step": 0,
                        "receiver_decoder_step": 0,
                    },
                    "ttproj": {
                        "method": method,
                        "lr": giver_meta_entry["lr"],
                        "steps": giver_meta_entry["steps"],
                        "micro_batch": giver_meta_entry["micro_batch"],
                        "giver_frame": (
                            "t=3 projected via TT-Pixel/TT-Latent using the "
                            "giver's original D0 initialization"),
                        "giver_t3_projection_residual_median": (
                            giver_meta_entry[
                                "t3_projection_residual_median"]),
                        "giver_t3_projection_residual_mean": (
                            giver_meta_entry[
                                "t3_projection_residual_mean"]),
                        "receiver_continuation": (
                            "standard pixel_rollout with untouched D0 "
                            "at t=4..7"),
                        "self_baseline_check": baseline,
                    },
                    "data": {
                        "clips": len(plan),
                        "videos": len(set(scenes)),
                        "positions": POSITION_COUNT,
                        "prefix": prefix,
                        "plan_sha256": plan_digest(plan),
                        "entry_masked": int((~valid).sum()),
                        "stride": STRIDE,
                        "size": SIZE,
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
                    "elapsed_s": round(time.time() - pair_started, 1),
                }
                write_json_file(output, metrics)
                written.append(str(output))
                overall = comparison["overall"]
                print(f"  pair {method} {giver}->{receiver}: "
                      f"cross/self={overall.get('nmse_ratio'):.4f} "
                      f"latent_ratio={overall.get('latent_mse_ratio'):.4f} "
                      f"dPSNR={overall.get('psnr_delta'):.3f} "
                      f"({time.time() - pair_started:.0f}s)", flush=True)
                del z_cross, cross_rows, cross_frames, cross_summary, \
                    cross_kinematics, comparison, paired
        del codec_r, model_r, z_receiver, self_rows, self_frames, \
            self_summary, self_matched, self_kinematics
        clear_cuda()

    # ---- Method-level aggregate summary; only write when all 9 pairs exist
    # so subset runs remain resumable without crashing. ----
    from .summary import aggregate_handoff_dir

    full_pairs = [(giver, receiver) for giver in CODECS
                  for receiver in CODECS]
    for method in active_methods:
        hd_method = HANDOFF_METHODS[method]
        if not all(handoff_metrics_path(root, method, g, r, seed).is_file()
                   for g, r in full_pairs):
            print(f"skip method summary for {method}: not all 9 pairs present",
                  flush=True)
            continue
        method_dir = ttproj_artifacts(root) / "handoff" / hd_method
        summary_payload = {
            "schema_version": 1,
            "experiment": "ttproj_handoff_summary",
            "protocol": "P1",
            "method": method,
            "seed": int(seed),
            "data": {
                "clips": len(plan),
                "videos": len(set(scenes)),
                "prefix": prefix,
                "plan_sha256": plan_digest(plan),
                "entry_masked": int((~valid).sum()),
            },
            "givers": giver_meta.get(method, {}),
            "aggregate": aggregate_handoff_dir(method_dir, seed=seed),
        }
        write_json_file(handoff_method_summary_path(root, method),
                        summary_payload)
        print(f"wrote method summary for {method}", flush=True)

    return {"written": written}


__all__ = ["run_handoff"]
