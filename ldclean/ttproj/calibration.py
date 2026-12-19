"""Step 1: 16-clip single-step round-trip calibration and lr lock."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..data.clevrer import load_group, plan_digest
from ..training.latents import latent_of
from .common import (
    build_formal_plan,
    clear_cuda,
    load_arm_decoder,
    load_codec,
    micro_batch_for,
    read_json,
    resolve_external,
    restore_decoder_state,
    snapshot_decoder_state,
    write_json_file,
)
from .config import (
    CALIB_CLIPS,
    CALIB_LRS,
    CALIB_STEPS,
    CODECS,
    EVAL_SEED,
    K_MAIN,
    METHODS,
    PLAN_SHA256,
    PSNR_GUARD_DB,
    SEED,
    SIZE,
    STRIDE,
    calibration_path,
    calibration_state_path,
    decoder_checkpoint,
)
from .projection import frame_psnr, project_trajectory, relative_r

# Every calibration statistic that must be finite for a candidate to be usable.
STAT_KEYS = (
    "residual_r_median",
    "residual_r_mean",
    "psnr_median",
    "psnr_mean",
    "l1_change_median",
    "l1_change_mean",
    "residual_r_initial_median",
    "residual_r_initial_mean",
    "psnr_initial_median",
    "psnr_initial_mean",
)


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fmt(value: Any, digits: int = 5, missing: str = "invalid") -> str:
    if not _finite_number(value):
        return missing
    return f"{float(value):.{digits}f}"


def _summary(values: Sequence[float]) -> dict[str, Any]:
    """Median/mean that are invalid (None) if any value is non-finite.

    Filtering NaN/Inf out would let a diverged optimization appear healthy
    from the surviving frames, so any non-finite value invalidates the whole
    statistic and records the finite fraction for diagnostics.
    """
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"median": None, "mean": None, "finite_fraction": 0.0}
    finite = np.isfinite(array)
    fraction = float(finite.mean())
    if not bool(finite.all()):
        return {"median": None, "mean": None, "finite_fraction": fraction}
    return {
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "finite_fraction": 1.0,
    }


def _require_summary(summary: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    if summary["median"] is None or summary["mean"] is None:
        raise RuntimeError(
            f"{label}: non-finite values detected "
            f"(finite_fraction={summary.get('finite_fraction')})")
    return summary


def _reference_stats(codec, z: torch.Tensor, x_gt: torch.Tensor, *,
                     batch: int = 32, label: str = "reference"
                     ) -> dict[str, Any]:
    """D0/D2 single-step round-trip statistics on the calibration frames."""
    residuals: list[float] = []
    psnrs: list[float] = []
    with torch.no_grad():
        for start in range(0, len(z), batch):
            zb = z[start:start + batch].to(codec.device).float()
            xb = x_gt[start:start + batch].to(codec.device).float()
            x0 = codec.decode(zb).float().clamp(0.0, 1.0)
            feedback = codec.encode(x0).float()
            residuals.extend(relative_r(feedback, zb).cpu().tolist())
            psnrs.extend(frame_psnr(x0, xb).cpu().tolist())
    r = _require_summary(_summary(residuals), f"{label} residual_r")
    p = _require_summary(_summary(psnrs), f"{label} psnr")
    return {
        "residual_r_median": r["median"],
        "residual_r_mean": r["mean"],
        "psnr_median": p["median"],
        "psnr_mean": p["mean"],
        "residual_r_finite_fraction": r["finite_fraction"],
        "psnr_finite_fraction": p["finite_fraction"],
        "n": len(residuals),
    }


def _eval_trajectory(codec, z: torch.Tensor, x_gt: torch.Tensor, *,
                     method: str, lr: float,
                     snapshot_steps: Sequence[int], micro_batch: int,
                     d0_stats: Mapping[str, Any], batch: int = 32
                     ) -> dict[int, dict[str, Any]]:
    """Evaluate all K snapshots of one (method, lr) Adam trajectory.

    The D0-initial residual and PSNR diagnostics are the same for every
    candidate of a codec and are reused from ``d0_stats`` instead of being
    recomputed for each grid point.
    """
    steps = [int(step) for step in snapshot_steps]
    residuals: dict[int, list[float]] = {step: [] for step in steps}
    psnrs: dict[int, list[float]] = {step: [] for step in steps}
    l1_changes: dict[int, list[float]] = {step: [] for step in steps}
    for start in range(0, len(z), batch):
        zb = z[start:start + batch].to(codec.device).float()
        gt = x_gt[start:start + batch].to(codec.device).float()
        outputs = project_trajectory(
            codec, zb, method, lr=float(lr), snapshot_steps=steps,
            micro_batch=int(micro_batch))
        for step in steps:
            snapshot = outputs[step]
            residuals[step].extend(
                snapshot.residual.detach().cpu().tolist())
            l1_changes[step].extend(
                snapshot.l1_change.detach().cpu().tolist())
            psnrs[step].extend(
                frame_psnr(snapshot.frames, gt).detach().cpu().tolist())
        del outputs

    results: dict[int, dict[str, Any]] = {}
    for step in steps:
        r = _summary(residuals[step])
        p = _summary(psnrs[step])
        l1 = _summary(l1_changes[step])
        results[step] = {
            "residual_r_median": r["median"],
            "residual_r_mean": r["mean"],
            "residual_r_finite_fraction": r["finite_fraction"],
            "psnr_median": p["median"],
            "psnr_mean": p["mean"],
            "psnr_finite_fraction": p["finite_fraction"],
            "psnr_initial_median": float(d0_stats["psnr_median"]),
            "psnr_initial_mean": float(d0_stats["psnr_mean"]),
            "residual_r_initial_median": float(
                d0_stats["residual_r_median"]),
            "residual_r_initial_mean": float(d0_stats["residual_r_mean"]),
            "l1_change_median": l1["median"],
            "l1_change_mean": l1["mean"],
            "l1_change_finite_fraction": l1["finite_fraction"],
            "n": len(residuals[step]),
        }
    return results


def select_config(records: Sequence[Mapping[str, Any]], *,
                  method: str, d0_psnr_median: float,
                  d2_official_r: float | None,
                  psnr_guard_db: float = PSNR_GUARD_DB) -> dict[str, Any]:
    """Deterministic K=10 lock rule.

    Reject K=10 candidates that contain any non-finite statistic, then reject
    candidates whose decoded PSNR drops more than ``psnr_guard_db`` below the
    D0-initial median PSNR, and choose the smallest residual R(z) median
    (ties broken by the smaller lr).  If no candidate passes the PSNR guard
    the calibration fails loudly rather than silently locking an unguarded
    configuration.
    """
    if not _finite_number(d0_psnr_median):
        raise RuntimeError(
            f"{method}: invalid D0 PSNR reference {d0_psnr_median!r}")
    if not _finite_number(psnr_guard_db) or float(psnr_guard_db) <= 0:
        raise RuntimeError(
            f"{method}: invalid PSNR guard {psnr_guard_db!r}")
    d0_psnr = float(d0_psnr_median)
    guard_threshold = d0_psnr - float(psnr_guard_db)
    k10_records = [
        dict(record) for record in records
        if int(record["steps"]) == K_MAIN
    ]
    if not k10_records:
        raise RuntimeError(f"{method}: no K={K_MAIN} calibration records")

    candidates: list[dict[str, Any]] = []
    nonfinite_rejected: list[dict[str, Any]] = []
    for record in k10_records:
        bad_keys = [key for key in STAT_KEYS
                    if not _finite_number(record.get(key))]
        if bad_keys:
            nonfinite_rejected.append({
                "lr": float(record["lr"])
                if _finite_number(record.get("lr")) else None,
                "steps": K_MAIN,
                "non_finite_keys": bad_keys,
                "finite_fractions": {
                    key: record.get(key)
                    for key in ("residual_r_finite_fraction",
                                "psnr_finite_fraction",
                                "l1_change_finite_fraction")
                    if key in record
                },
            })
        else:
            candidates.append(record)
    if not candidates:
        raise RuntimeError(
            f"{method}: all K={K_MAIN} records contain non-finite "
            f"statistics: {nonfinite_rejected}")

    guard = [
        record for record in candidates
        if float(record["psnr_median"]) >= guard_threshold
    ]
    guard_rejected = [
        {"lr": float(record["lr"]),
         "psnr_median": float(record["psnr_median"])}
        for record in candidates
        if float(record["psnr_median"]) < guard_threshold
    ]
    if not guard:
        raise RuntimeError(
            f"{method}: no K={K_MAIN} candidate passes PSNR guard "
            f"(threshold={guard_threshold:.4f} dB = D0 {d0_psnr:.4f} - "
            f"{float(psnr_guard_db):g} dB); rejected={guard_rejected}")

    best = min(guard, key=lambda item: (
        float(item["residual_r_median"]), float(item["lr"]),
        int(item["steps"])))
    d2_ref = float(d2_official_r) if _finite_number(d2_official_r) else None
    selected: dict[str, Any] = {
        "lr": float(best["lr"]),
        "steps": K_MAIN,
        "residual_r_median": float(best["residual_r_median"]),
        "residual_r_mean": float(best["residual_r_mean"]),
        "psnr_median": float(best["psnr_median"]),
        "psnr_drop_db": float(d0_psnr - float(best["psnr_median"])),
        "passes_psnr_guard": True,
        "psnr_guard_threshold_db": float(guard_threshold),
        "guard_pool_size": len(guard),
        "candidate_pool_size": len(candidates),
        "k10_candidate_count": len(k10_records),
        "k10_nonfinite_rejected": nonfinite_rejected,
        "guard_rejected": guard_rejected,
        "d2_official_r": d2_ref,
        "passes_d2_reference": (
            bool(float(best["residual_r_median"]) <= d2_ref)
            if d2_ref is not None else None),
        "psnr_guard_db": float(psnr_guard_db),
        "selection_rule": (
            "K=10; reject non-finite statistics; reject PSNR median < "
            f"D0_initial_PSNR_median - {float(psnr_guard_db):g} dB; "
            "minimize residual_r_median, tie -> lower lr"
        ),
    }
    k20 = [
        dict(record) for record in records
        if int(record["steps"]) == 20
        and all(_finite_number(record.get(key)) for key in STAT_KEYS)
    ]
    if k20:
        best20 = min(k20, key=lambda item: (
            float(item["residual_r_median"]), float(item["lr"])))
        selected["k20_reference"] = {
            "lr": float(best20["lr"]),
            "residual_r_median": float(best20["residual_r_median"]),
            "residual_r_mean": float(best20["residual_r_mean"]),
            "psnr_median": float(best20["psnr_median"]),
        }
        selected["not_converged_at_k10"] = bool(
            float(best["residual_r_median"])
            > 1.5 * float(best20["residual_r_median"]))
    return selected


def _state_metadata(*, seed: int, psnr_guard_db: float,
                    micro_batch_override: int,
                    calibration_plan_sha: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "seed": int(seed),
        "plan_sha256": PLAN_SHA256,
        "calibration_plan_sha256": calibration_plan_sha,
        "calib_clips": CALIB_CLIPS,
        "calib_steps": [int(step) for step in CALIB_STEPS],
        "calib_lrs": {
            method: [float(lr) for lr in CALIB_LRS[method]]
            for method in METHODS
        },
        "psnr_guard_db": float(psnr_guard_db),
        "micro_batch_override": int(micro_batch_override),
    }


def run_calibration(root: Path, *, external: Mapping[str, str] | None = None,
                    device: str = "cuda", codecs: Sequence[str] = CODECS,
                    micro_batch_override: int = 0,
                    psnr_guard_db: float = PSNR_GUARD_DB,
                    seed: int = SEED, force: bool = False) -> dict[str, Any]:
    root = Path(root)
    external = dict(external) if external is not None else resolve_external(root)
    output = calibration_path(root)
    if output.is_file() and not force:
        print(f"calibration already exists: {output} (use --force to rerun)",
              flush=True)
        return read_json(output)

    plan, valid = build_formal_plan(root, external)
    calib_plan = plan[:CALIB_CLIPS]
    pixels = load_group(calib_plan, STRIDE, SIZE)
    x_gt = (torch.from_numpy(pixels).permute(0, 1, 4, 2, 3)
            .float().div_(255.0).reshape(-1, 3, SIZE, SIZE))
    n_frames = len(x_gt)
    started = time.time()
    calib_plan_sha = plan_digest(calib_plan)
    state_meta = _state_metadata(
        seed=seed, psnr_guard_db=psnr_guard_db,
        micro_batch_override=int(micro_batch_override),
        calibration_plan_sha=calib_plan_sha)
    state_path = calibration_state_path(root)

    state: dict[str, Any] | None = None
    if state_path.is_file() and not force:
        existing = read_json(state_path)
        mismatches = [
            key for key, value in state_meta.items()
            if existing.get(key) != value
        ]
        if mismatches:
            raise RuntimeError(
                f"calibration state {state_path} is incompatible with the "
                f"current settings ({mismatches}); rerun with --force")
        state = existing
        state.setdefault("results", {})
        state.setdefault("locked", {})
        print(f"resuming calibration state from {state_path}", flush=True)
    if state is None:
        state = {**state_meta, "results": {}, "locked": {},
                 "elapsed_s": 0.0}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_file(state_path, state)

    results: dict[str, Any] = {}
    locked: dict[str, Any] = {}

    for codec_name in codecs:
        micro_batch = micro_batch_for(codec_name, micro_batch_override)
        existing = state["results"].get(codec_name)
        if (isinstance(existing, Mapping)
                and "d0" in existing and "d2" in existing
                and all(method in existing.get("methods", {})
                        for method in METHODS)):
            if existing.get("micro_batch") != micro_batch:
                raise RuntimeError(
                    f"calibration state for {codec_name} has micro_batch="
                    f"{existing.get('micro_batch')}, expected {micro_batch}; "
                    "rerun with --force")
            print(f"calibration {codec_name}: reusing completed codec "
                  f"from state", flush=True)
            results[codec_name] = existing
            for method in METHODS:
                selected = existing["methods"][method]["selected"]
                locked.setdefault(codec_name, {})[method] = {
                    "lr": float(selected["lr"]),
                    "steps": K_MAIN,
                    "micro_batch": int(selected["micro_batch"]),
                    "residual_r_median": float(selected["residual_r_median"]),
                    "psnr_median": float(selected["psnr_median"]),
                }
                print(f"  reused locked {method}: lr={selected['lr']:g}, "
                      f"R={_fmt(selected['residual_r_median'])}",
                      flush=True)
            continue

        codec = load_codec(codec_name, external, device=device, size=SIZE)
        if existing is None:
            codec_state: dict[str, Any] = {
                "channels": codec.channels,
                "hw": codec.hw,
                "micro_batch": micro_batch,
                "methods": {},
            }
        else:
            if (existing.get("micro_batch") != micro_batch
                    or int(existing.get("channels", codec.channels))
                    != codec.channels
                    or int(existing.get("hw", codec.hw)) != codec.hw):
                raise RuntimeError(
                    f"calibration state for {codec_name} does not match "
                    "the current codec/micro_batch settings; rerun with "
                    "--force")
            codec_state = dict(existing)
            codec_state.setdefault("methods", {})
            print(f"calibration {codec_name}: resuming partial state",
                  flush=True)
        latents = latent_of(pixels, codec, 8, 32, SIZE)
        z = latents.reshape(-1, codec.channels, codec.hw, codec.hw).float()
        print(f"calibration {codec_name}: {n_frames} frames "
              f"(first {CALIB_CLIPS} clips), micro_batch={micro_batch}",
              flush=True)

        if "d0" in codec_state and "d2" in codec_state:
            d0 = codec_state["d0"]
            d2_stats = codec_state["d2"]
            print("  using cached D0/D2 reference statistics", flush=True)
        else:
            d0 = _reference_stats(
                codec, z, x_gt, label=f"{codec_name}:D0")
            print(f"  D0 reference: R median={_fmt(d0['residual_r_median'])} "
                  f"PSNR={_fmt(d0['psnr_median'], 2)}", flush=True)

            d2_path = decoder_checkpoint(root, "decoder_idem", codec_name, seed)
            official_d2 = None
            metrics_path = (root / "artifacts" / "decoder_idem" / codec_name
                            / f"seed-{seed}" / "metrics.json")
            if metrics_path.is_file():
                value = (read_json(metrics_path).get("final", {})
                         .get("val", {}).get("idem"))
                if _finite_number(value):
                    official_d2 = float(value)
                else:
                    print(f"  WARNING: non-finite official D2 idem in "
                          f"{metrics_path}", flush=True)
            base_decoder = snapshot_decoder_state(codec)
            d2_stats: dict[str, Any] = {"official_val_idem": official_d2}
            if d2_path.is_file():
                load_arm_decoder(codec, root, "decoder_idem", codec_name,
                                 role=f"{codec_name}:D2_calibration",
                                 seed=seed)
                d2_stats.update(_reference_stats(
                    codec, z, x_gt, label=f"{codec_name}:D2"))
                restore_decoder_state(codec, base_decoder)
            else:
                print(f"  WARNING: missing D2 checkpoint {d2_path}",
                      flush=True)
            codec_state["d0"] = d0
            codec_state["d2"] = d2_stats
            state["results"][codec_name] = codec_state
            state["elapsed_s"] = round(time.time() - started, 1)
            write_json_file(state_path, state)

        method_results: dict[str, Any] = {}
        for method in METHODS:
            if method in codec_state["methods"]:
                method_entry = codec_state["methods"][method]
                print(f"  reused {codec_name}:{method} from state",
                      flush=True)
            else:
                records: list[dict[str, Any]] = []
                for lr in CALIB_LRS[method]:
                    t0 = time.time()
                    stats_by_step = _eval_trajectory(
                        codec, z, x_gt, method=method, lr=float(lr),
                        snapshot_steps=CALIB_STEPS,
                        micro_batch=micro_batch, d0_stats=d0)
                    elapsed = round(time.time() - t0, 2)
                    for steps in CALIB_STEPS:
                        stats = stats_by_step[int(steps)]
                        record = {
                            "method": method,
                            "lr": float(lr),
                            "steps": int(steps),
                            "micro_batch": micro_batch,
                            **stats,
                            "elapsed_s": elapsed,
                        }
                        records.append(record)
                        print(
                            f"  {method} lr={lr:g} K={steps:2d}: "
                            f"R={_fmt(record['residual_r_median'])} "
                            f"PSNR={_fmt(record['psnr_median'], 2)} "
                            f"L1chg={_fmt(record['l1_change_median'], 4)} "
                            f"{elapsed:.1f}s",
                            flush=True,
                        )
                d2_official = d2_stats.get("official_val_idem")
                if _finite_number(d2_official):
                    d2_ref: float | None = float(d2_official)
                elif _finite_number(d2_stats.get("residual_r_median")):
                    d2_ref = float(d2_stats["residual_r_median"])
                else:
                    d2_ref = None
                selected = select_config(
                    records, method=method,
                    d0_psnr_median=float(d0["psnr_median"]),
                    d2_official_r=d2_ref,
                    psnr_guard_db=psnr_guard_db)
                selected["micro_batch"] = micro_batch
                method_entry = {
                    "records": records,
                    "selected": selected,
                }
                codec_state["methods"][method] = method_entry
                state["results"][codec_name] = codec_state
                state["locked"] = locked
                state["elapsed_s"] = round(time.time() - started, 1)
                write_json_file(state_path, state)
                print(f"  -> locked {method}: lr={selected['lr']:g}, "
                      f"R={_fmt(selected['residual_r_median'])}, "
                      f"PSNR={_fmt(selected['psnr_median'], 2)} "
                      f"(D2 official R={d2_ref})", flush=True)

            method_results[method] = method_entry
            selected = method_entry["selected"]
            locked.setdefault(codec_name, {})[method] = {
                "lr": float(selected["lr"]),
                "steps": K_MAIN,
                "micro_batch": int(selected["micro_batch"]),
                "residual_r_median": float(selected["residual_r_median"]),
                "psnr_median": float(selected["psnr_median"]),
            }

        codec_state.update({
            "channels": codec.channels,
            "hw": codec.hw,
            "micro_batch": micro_batch,
            "d0": d0,
            "d2": d2_stats,
            "methods": {method: codec_state["methods"][method]
                        for method in METHODS},
        })
        results[codec_name] = codec_state
        state["results"][codec_name] = codec_state
        state["locked"] = locked
        state["elapsed_s"] = round(time.time() - started, 1)
        write_json_file(state_path, state)
        del codec, latents, z
        clear_cuda()

    payload = {
        "schema_version": 1,
        "experiment": "ttproj_calibration",
        "seed": int(seed),
        "data": {
            "source": f"first {CALIB_CLIPS} clips of formal validation plan",
            "clips": CALIB_CLIPS,
            "frames_per_clip": 8,
            "frames": n_frames,
            "plan_sha256": PLAN_SHA256,
            "calibration_plan_sha256": calib_plan_sha,
            "eval_seed": EVAL_SEED,
            "stride": STRIDE,
            "size": SIZE,
            "entry_masked": int((~valid).sum()),
        },
        "grid": {
            "tt_pixel": {
                "lrs": [float(lr) for lr in CALIB_LRS["tt_pixel"]],
                "steps": [int(step) for step in CALIB_STEPS],
                "objective": "mean_l1 + 1.0 * relative_latent_mse",
                "alpha": 1.0,
            },
            "tt_latent": {
                "lrs": [float(lr) for lr in CALIB_LRS["tt_latent"]],
                "steps": [int(step) for step in CALIB_STEPS],
                "objective": "relative_latent_mse with STE clamp",
            },
        },
        "psnr_guard_db": float(psnr_guard_db),
        "selection_rule": (
            "At K=10, reject non-finite statistics, reject PSNR below "
            "D0-initial median minus psnr_guard_db; minimize "
            "residual_r_median (tie: smaller lr).  Fail if no candidate "
            "passes the PSNR guard."
        ),
        "results": results,
        "locked": locked,
        "elapsed_s": round(time.time() - started, 1),
    }
    write_json_file(output, payload)
    print(f"wrote {output} in {payload['elapsed_s']}s", flush=True)
    return payload


__all__ = ["run_calibration", "select_config"]
