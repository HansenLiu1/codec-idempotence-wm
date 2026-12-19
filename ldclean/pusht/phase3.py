"""Phase 3: action-conditioned rollouts, 2x2 handoff and qualitative export."""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from .common import (
    base_decoder_state, build_codec, clear_cuda, decoder_checkpoint_path,
    decoder_checkpoint_state, f0_checkpoint_path, get_action_stats,
    get_plans, log, save_json, set_decoder_state, setup_paths,
)
from .config import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CODECS, DEFAULT_EXTERNAL, FRAMESKIP,
    PROTOCOL_ARMS, PROTOCOLS, SEED, SIZE, SUPERVISE_START, VAL_FRAMES,
)
from .data import PushTData, plan_digest
from .metrics import (
    bootstrap_stat, encode_clips, masks_from_rgb, summarize_rows,
    teacher_forced_summary,
)
from .model import load_action_predictor
from .rollout import (
    BASE_KEYS, DETECTION_KEYS, FEEDBACK_KEYS, giver_pixels_at3,
    handoff_cross_rows, rollout_rows, subset_rows, summarize_rollout,
)

ARM_DIRS = {"latent": "latent", "pixel_d0": "pixel_d0",
            "pixel_d1": "pixel_d1", "pixel_d2": "pixel_d2"}
ARM_TO_DECODER = {"pixel_d0": "d0", "pixel_d1": "d1", "pixel_d2": "d2"}


# --------------------------------------------------------------------------
# Shared setup helpers
# --------------------------------------------------------------------------
def _setup_codec_and_f0(artifacts: Path, codec_name: str, seed: int,
                        device: str):
    codec = build_codec(codec_name, device=device, resolution=SIZE)
    codec.to_accel()
    base_state = base_decoder_state(codec)
    checkpoint = f0_checkpoint_path(artifacts, codec_name, seed)
    state, model = load_action_predictor(checkpoint, device=device)
    if state.get("codec") != codec_name:
        raise RuntimeError(f"F0 checkpoint codec mismatch: {checkpoint}")
    sigma = state["sigma"].float()
    return codec, base_state, model, sigma


def _set_decoder_for_arm(codec, codec_name: str, arm: str,
                         base_state: Mapping[str, torch.Tensor],
                         decoder_states: Mapping[tuple[str, str], Mapping[str, torch.Tensor]]
                         ) -> None:
    if arm == "d0":
        set_decoder_state(codec, base_state)
    else:
        set_decoder_state(codec, decoder_states[(codec_name, arm)])


def _load_decoder_states(artifacts: Path, codec_name: str, channels: int,
                         hw: int, seed: int
                         ) -> dict[str, dict[str, torch.Tensor]]:
    out = {}
    for arm, path_kind in (("d1", "d1"), ("d2", "d2")):
        path = decoder_checkpoint_path(artifacts, path_kind, codec_name, seed)
        if path.is_file():
            out[(codec_name, arm)] = decoder_checkpoint_state(
                path, codec_name, channels, hw, arm)
    return out


# --------------------------------------------------------------------------
# Rollout command
# --------------------------------------------------------------------------
def run_rollout(root: Path | str | None = None,
                pusht_root: Path | str | None = None,
                codecs: list[str] | None = None,
                arms: list[str] | None = None,
                seed: int = SEED, device: str = "cuda") -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    data = PushTData(pusht_path)
    split, plans = get_plans(data, artifacts)
    action_stats = get_action_stats(data, split, artifacts)
    val_plan = plans["val"]
    episodes = [int(item["episode"]) for item in val_plan]
    actions = data.normalise_actions(
        data.macro_actions_raw(val_plan, 12), action_stats)
    codecs = codecs or list(CODECS)
    arms = arms or ["latent", "pixel_d0", "pixel_d1", "pixel_d2"]
    results: dict[str, Any] = {}
    for codec_name in codecs:
        log(f"rollout {codec_name} arms={arms}")
        codec, base_state, model, sigma = _setup_codec_and_f0(
            artifacts, codec_name, seed, device)
        decoder_states = _load_decoder_states(
            artifacts, codec_name, int(codec.channels), int(codec.hw), seed)
        val_pixels = data.load_pixels(val_plan)
        latents = encode_clips(val_pixels, codec)
        gt_cache: dict[tuple[int, int], dict[str, Any]] = {}
        for arm in arms:
            if arm not in ARM_DIRS:
                raise ValueError(f"unknown rollout arm {arm!r}")
            log(f"  {codec_name} {arm}")
            t0 = time.time()
            if arm == "latent":
                set_decoder_state(codec, base_state)
            else:
                dec_arm = ARM_TO_DECODER[arm]
                if dec_arm == "d0":
                    set_decoder_state(codec, base_state)
                else:
                    if (codec_name, dec_arm) not in decoder_states:
                        raise RuntimeError(
                            f"missing decoder checkpoint {codec_name} {dec_arm}")
                    set_decoder_state(codec,
                                      decoder_states[(codec_name, dec_arm)])
            rows = rollout_rows(
                model, codec, arm, pixels=val_pixels, latents=latents,
                actions=actions, episodes=episodes, sigma=sigma,
                gt_cache=gt_cache, batch=16, device=device,
                horizon_frames=10)
            for horizon in (5, 10):
                positions = list(range(horizon))
                summary = summarize_rollout(
                    rows, positions=positions, draws=BOOTSTRAP_DRAWS,
                    seed=BOOTSTRAP_SEED, pixel=(arm != "latent"))
                payload = {
                    "schema_version": 1,
                    "phase": "phase3-rollout",
                    "codec": codec_name,
                    "arm": arm,
                    "arm_dir": ARM_DIRS[arm],
                    "seed": int(seed),
                    "horizon": int(horizon),
                    "positions": positions,
                    "n_clips": len(val_plan),
                    "bootstrap_draws": BOOTSTRAP_DRAWS,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "data": {
                        "val_sha256": plans["hashes"]["val_sha256"],
                        "split_sha256": split["split_sha256"],
                    },
                    "metrics_definition": {
                        "mse_over_copy": "median(latent_mse)/median(copy_latent_mse)",
                        "detection": "fraction of frames with non-empty mask",
                        "bootstrap": "whole-episode resampling over 256 val episodes",
                    },
                    "summary": summary,
                }
                out = (artifacts / "rollout" / ARM_DIRS[arm] / codec_name /
                       f"seed-{seed}" / f"metrics_{horizon}step.json")
                save_json(out, payload)
                overall = summary["overall"]
                log(f"    {arm} {horizon}step: nmse="
                    f"{overall['nmse']['value']:.4f} mse/copy="
                    f"{overall['mse_over_copy']:.4f} psnr="
                    f"{overall['psnr']['value']:.2f} "
                    f"iou={overall['tblock_iou']['value']:.3f}")
            results[f"{codec_name}:{arm}"] = {
                "elapsed_s": round(time.time() - t0, 1)}
            del rows
        codec.to_cpu()
        del codec, base_state, model, decoder_states, val_pixels, latents
        clear_cuda()
    return results


# --------------------------------------------------------------------------
# Handoff command
# --------------------------------------------------------------------------
COMPARE_KEYS = (
    "cross_over_self_latent_mse", "cross_over_self_nmse",
    "psnr_delta", "cross_mse_over_copy", "self_mse_over_copy",
    "tblock_iou_cross", "tblock_iou_self", "tblock_iou_delta",
    "tblock_centroid_err_cross", "tblock_centroid_err_self",
    "tblock_centroid_err_delta", "agent_centroid_err_cross",
    "agent_centroid_err_self", "agent_centroid_err_delta",
    "mask_detect_rate_cross", "mask_detect_rate_self",
)


def _value(summary: Mapping[str, Any], key: str) -> float | None:
    entry = summary.get("overall", {}).get(key)
    if isinstance(entry, dict):
        return entry.get("value")
    return None


def _ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or abs(float(b)) < 1e-12:
        return None
    return float(a) / float(b)


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def compare_summaries(cross: Mapping[str, Any], self_: Mapping[str, Any]
                      ) -> dict[str, float | None]:
    c_mse = _value(cross, "latent_mse")
    s_mse = _value(self_, "latent_mse")
    c_nmse = _value(cross, "nmse")
    s_nmse = _value(self_, "nmse")
    c_psnr = _value(cross, "psnr")
    s_psnr = _value(self_, "psnr")
    c_copy = _value(cross, "copy_latent_mse")
    s_copy = _value(self_, "copy_latent_mse")
    c_iou = _value(cross, "tblock_iou")
    s_iou = _value(self_, "tblock_iou")
    c_terr = _value(cross, "tblock_centroid_err_px")
    s_terr = _value(self_, "tblock_centroid_err_px")
    c_aerr = _value(cross, "agent_centroid_err_px")
    s_aerr = _value(self_, "agent_centroid_err_px")
    c_det = _value(cross, "tblock_detected")
    s_det = _value(self_, "tblock_detected")
    return {
        "cross_over_self_latent_mse": _ratio(c_mse, s_mse),
        "cross_over_self_nmse": _ratio(c_nmse, s_nmse),
        "psnr_delta": _delta(c_psnr, s_psnr),
        "cross_mse_over_copy": _ratio(c_mse, c_copy),
        "self_mse_over_copy": _ratio(s_mse, s_copy),
        "tblock_iou_cross": c_iou,
        "tblock_iou_self": s_iou,
        "tblock_iou_delta": _delta(c_iou, s_iou),
        "tblock_centroid_err_cross": c_terr,
        "tblock_centroid_err_self": s_terr,
        "tblock_centroid_err_delta": _delta(c_terr, s_terr),
        "agent_centroid_err_cross": c_aerr,
        "agent_centroid_err_self": s_aerr,
        "agent_centroid_err_delta": _delta(c_aerr, s_aerr),
        "mask_detect_rate_cross": c_det,
        "mask_detect_rate_self": s_det,
    }


def _episode_aggregate(rows: Mapping[str, list[Any]], key: str,
                       positions: Sequence[int], mode: str = "mean"
                       ) -> tuple[list[int], np.ndarray]:
    """Aggregate a row metric per episode over the requested positions."""
    pos_set = set(int(p) for p in positions)
    buckets: dict[int, list[float]] = {}
    for i, p in enumerate(rows["position"]):
        if int(p) not in pos_set:
            continue
        ep = int(rows["video"][i])
        value = rows[key][i]
        if value is None:
            continue
        try:
            fv = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            buckets.setdefault(ep, []).append(fv)
    episodes = sorted(set(int(v) for v in rows["video"]))
    out = np.full(len(episodes), np.nan, dtype=float)
    index = {ep: i for i, ep in enumerate(episodes)}
    for ep, values in buckets.items():
        if values:
            out[index[ep]] = (float(np.mean(values)) if mode == "mean"
                              else float(np.median(values)))
    return episodes, out


def _compare_episode_arrays(cross_rows, self_rows, positions
                            ) -> tuple[list[int], dict[str, np.ndarray]]:
    episodes = sorted(set(int(v) for v in cross_rows["video"]))
    def agg(rows, key, mode="mean"):
        eps, arr = _episode_aggregate(rows, key, positions, mode=mode)
        if eps != episodes:
            mapping = {ep: arr[i] for i, ep in enumerate(eps)}
            arr = np.asarray([mapping.get(ep, np.nan) for ep in episodes])
        return arr
    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(b) > 1e-12, a / b, np.nan)
    c_mse = agg(cross_rows, "latent_mse")
    s_mse = agg(self_rows, "latent_mse")
    c_nmse = agg(cross_rows, "nmse")
    s_nmse = agg(self_rows, "nmse")
    c_psnr = agg(cross_rows, "psnr")
    s_psnr = agg(self_rows, "psnr")
    c_copy = agg(cross_rows, "copy_latent_mse")
    s_copy = agg(self_rows, "copy_latent_mse")
    c_iou = agg(cross_rows, "tblock_iou")
    s_iou = agg(self_rows, "tblock_iou")
    c_terr = agg(cross_rows, "tblock_centroid_err_px")
    s_terr = agg(self_rows, "tblock_centroid_err_px")
    c_aerr = agg(cross_rows, "agent_centroid_err_px")
    s_aerr = agg(self_rows, "agent_centroid_err_px")
    c_det = agg(cross_rows, "tblock_detected")
    s_det = agg(self_rows, "tblock_detected")
    return episodes, {
        "cross_over_self_latent_mse": ratio(c_mse, s_mse),
        "cross_over_self_nmse": ratio(c_nmse, s_nmse),
        "psnr_delta": c_psnr - s_psnr,
        "cross_mse_over_copy": ratio(c_mse, c_copy),
        "self_mse_over_copy": ratio(s_mse, s_copy),
        "tblock_iou_cross": c_iou,
        "tblock_iou_self": s_iou,
        "tblock_iou_delta": c_iou - s_iou,
        "tblock_centroid_err_cross": c_terr,
        "tblock_centroid_err_self": s_terr,
        "tblock_centroid_err_delta": c_terr - s_terr,
        "agent_centroid_err_cross": c_aerr,
        "agent_centroid_err_self": s_aerr,
        "agent_centroid_err_delta": c_aerr - s_aerr,
        "mask_detect_rate_cross": c_det,
        "mask_detect_rate_self": s_det,
    }


def _protocol_aggregate(pair_payloads: Mapping[str, Mapping[str, Any]],
                        selected_pairs: Sequence[str], horizon: int,
                        *, draws: int = BOOTSTRAP_DRAWS,
                        seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Bootstrap protocol-level metrics across episodes (mean over pairs)."""
    positions = list(range(1, horizon))
    pair_arrays: dict[str, dict[str, np.ndarray]] = {}
    pair_episodes: dict[str, list[int]] = {}
    pair_values: dict[str, dict[str, float | None]] = {}
    for pair in selected_pairs:
        payload = pair_payloads[pair][horizon]
        episodes, arrays = _compare_episode_arrays(
            payload["cross_rows"], payload["self_rows"], positions)
        pair_episodes[pair] = episodes
        pair_arrays[pair] = arrays
        pair_values[pair] = payload["comparison"]
    all_eps = sorted({ep for eps in pair_episodes.values() for ep in eps})
    result: dict[str, Any] = {}
    for key in COMPARE_KEYS:
        stacked = []
        for pair in selected_pairs:
            lookup = {ep: pair_arrays[pair][key][i]
                      for i, ep in enumerate(pair_episodes[pair])}
            stacked.append(np.asarray([lookup.get(ep, np.nan)
                                       for ep in all_eps]))
        matrix = np.stack(stacked, axis=0)  # [pairs, E]
        with np.errstate(invalid="ignore"):
            aggregated = np.nanmean(matrix, axis=0)
        ci = bootstrap_stat(aggregated.tolist(), all_eps, stat="median",
                            draws=draws, seed=seed)
        pair_vals = [pair_values[pair].get(key) for pair in selected_pairs]
        numeric = [float(v) for v in pair_vals if v is not None]
        result[key] = {
            "value": ci["value"] if ci else None,
            "ci": ci["ci"] if ci else None,
            "n_episodes": ci["n_episodes"] if ci else 0,
            "mean_of_pair_values": (float(np.mean(numeric))
                                    if numeric else None),
            "pair_values": {pair: pair_values[pair].get(key)
                            for pair in selected_pairs},
        }
    return result


def run_handoff(root: Path | str | None = None,
                pusht_root: Path | str | None = None,
                seed: int = SEED, device: str = "cuda",
                protocols: list[str] | None = None
                ) -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    data = PushTData(pusht_path)
    split, plans = get_plans(data, artifacts)
    action_stats = get_action_stats(data, split, artifacts)
    val_plan = plans["val"]
    episodes = [int(item["episode"]) for item in val_plan]
    actions = data.normalise_actions(
        data.macro_actions_raw(val_plan, 12), action_stats)
    val_pixels = data.load_pixels(val_plan)

    codec_objs = {}
    base_states = {}
    models = {}
    sigmas = {}
    latents = {}
    decoder_states: dict[tuple[str, str], Mapping[str, torch.Tensor]] = {}
    for codec_name in CODECS:
        codec, base_state, model, sigma = _setup_codec_and_f0(
            artifacts, codec_name, seed, device)
        codec_objs[codec_name] = codec
        base_states[codec_name] = base_state
        models[codec_name] = model
        sigmas[codec_name] = sigma
        decoder_states.update(_load_decoder_states(
            artifacts, codec_name, int(codec.channels), int(codec.hw), seed))
        log(f"encoding val latents for {codec_name}")
        latents[codec_name] = encode_clips(val_pixels, codec)

    gt_cache: dict[tuple[int, int], dict[str, Any]] = {}
    # Pre-compute self rollouts for every required (receiver codec, arm).
    self_rows: dict[tuple[str, str], dict[str, list[Any]]] = {}
    required_arms = sorted(set(
        (receiver, PROTOCOL_ARMS[p][1])
        for p in PROTOCOLS for receiver in CODECS))
    for receiver, arm in required_arms:
        log(f"self rollout receiver={receiver} arm={arm}")
        _set_decoder_for_arm(codec_objs[receiver], receiver, arm,
                             base_states[receiver], decoder_states)
        self_rows[(receiver, arm)] = rollout_rows(
            models[receiver], codec_objs[receiver], f"pixel_{arm}",
            pixels=val_pixels, latents=latents[receiver],
            actions=actions, episodes=episodes, sigma=sigmas[receiver],
            gt_cache=gt_cache, batch=16, device=device,
            horizon_frames=10)

    protocols = protocols or list(PROTOCOLS)
    all_results: dict[str, Any] = {}
    for protocol in protocols:
        if protocol not in PROTOCOL_ARMS:
            raise ValueError(f"unknown protocol {protocol!r}")
        giver_arm, receiver_arm = PROTOCOL_ARMS[protocol]
        log(f"protocol {protocol}: giver={giver_arm} receiver={receiver_arm}")
        # Pre-compute giver t=3 pixels for each giver codec.
        giver_pixels: dict[str, torch.Tensor] = {}
        for giver in CODECS:
            _set_decoder_for_arm(codec_objs[giver], giver, giver_arm,
                                 base_states[giver], decoder_states)
            giver_pixels[giver] = giver_pixels_at3(
                models[giver], codec_objs[giver], latents[giver], actions,
                batch=16, device=device)
        pair_payloads: dict[str, dict[int, dict[str, Any]]] = {}
        for giver in CODECS:
            for receiver in CODECS:
                pair = f"{giver}__to__{receiver}"
                log(f"  pair {protocol} {pair}")
                _set_decoder_for_arm(codec_objs[receiver], receiver,
                                     receiver_arm,
                                     base_states[receiver], decoder_states)
                cross_rows = handoff_cross_rows(
                    models[receiver], codec_objs[receiver],
                    pixels=val_pixels,
                    receiver_latents_gt=latents[receiver],
                    actions=actions, giver_pixels=giver_pixels[giver],
                    episodes=episodes, sigma=sigmas[receiver],
                    gt_cache=gt_cache, batch=16, device=device,
                    horizon_frames=10)
                srows = self_rows[(receiver, receiver_arm)]
                pair_payloads[pair] = {}
                for horizon in (5, 10):
                    positions = list(range(1, horizon))
                    cross_summary = summarize_rollout(
                        cross_rows, positions=positions,
                        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                        pixel=True)
                    self_summary = summarize_rollout(
                        srows, positions=positions,
                        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                        pixel=True)
                    comparison = compare_summaries(cross_summary, self_summary)
                    payload = {
                        "schema_version": 1,
                        "phase": "phase3-handoff",
                        "protocol": protocol,
                        "giver": giver,
                        "receiver": receiver,
                        "pair": pair,
                        "giver_decoder": giver_arm,
                        "receiver_decoder": receiver_arm,
                        "seed": int(seed),
                        "horizon": int(horizon),
                        "positions": positions,
                        "continuation_t": [SUPERVISE_START + p
                                           for p in positions],
                        "n_clips": len(val_plan),
                        "bootstrap_draws": BOOTSTRAP_DRAWS,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                        "data": {"val_sha256": plans["hashes"]["val_sha256"],
                                 "split_sha256": split["split_sha256"]},
                        "cross_summary": cross_summary,
                        "self_summary": self_summary,
                        "comparison": comparison,
                    }
                    out = (artifacts / "handoff" / protocol / pair /
                           f"seed-{seed}" / f"metrics_{horizon}step.json")
                    save_json(out, payload)
                    pair_payloads[pair][horizon] = {
                        "cross_rows": cross_rows,
                        "self_rows": srows,
                        "comparison": comparison,
                        "cross_summary": cross_summary,
                        "self_summary": self_summary,
                    }
                    log(f"    {protocol} {pair} {horizon}step "
                        f"cross/self={comparison['cross_over_self_latent_mse']} "
                        f"dPSNR={comparison['psnr_delta']}")
                del cross_rows
        all_pairs = [f"{g}__to__{r}" for g in CODECS for r in CODECS]
        offdiag = [f"{g}__to__{r}" for g in CODECS for r in CODECS
                   if g != r]
        for horizon in (5, 10):
            summary = {
                "schema_version": 1,
                "phase": "phase3-handoff-summary",
                "protocol": protocol,
                "giver_decoder": giver_arm,
                "receiver_decoder": receiver_arm,
                "seed": int(seed),
                "horizon": int(horizon),
                "n_clips": len(val_plan),
                "all_pairs": all_pairs,
                "offdiag_pairs": offdiag,
                "data": {"val_sha256": plans["hashes"]["val_sha256"],
                         "split_sha256": split["split_sha256"]},
                "pairs": {pair: pair_payloads[pair][horizon]["comparison"]
                          for pair in all_pairs},
                "pair_cross_summary_overall": {
                    pair: pair_payloads[pair][horizon][
                        "cross_summary"]["overall"]
                    for pair in all_pairs},
                "pair_self_summary_overall": {
                    pair: pair_payloads[pair][horizon][
                        "self_summary"]["overall"]
                    for pair in all_pairs},
                "ALL_4": _protocol_aggregate(
                    pair_payloads, all_pairs, horizon),
                "OFF_DIAG_2": _protocol_aggregate(
                    pair_payloads, offdiag, horizon),
            }
            out = artifacts / "handoff" / protocol / \
                f"summary_{horizon}step.json"
            save_json(out, summary)
            log(f"  wrote {out}")
        all_results[protocol] = {
            pair: {h: pair_payloads[pair][h]["comparison"]
                   for h in (5, 10)} for pair in pair_payloads}
        del pair_payloads, giver_pixels
        clear_cuda()

    for codec_name in CODECS:
        codec_objs[codec_name].to_cpu()
    del codec_objs, models, latents, self_rows, val_pixels, gt_cache
    clear_cuda()
    return all_results


# --------------------------------------------------------------------------
# Qualitative export
# --------------------------------------------------------------------------
@torch.no_grad()
def _rollout_frames(model, codec, latents: torch.Tensor, actions: torch.Tensor,
                    *, n_steps: int = 10, device: str = "cuda"
                    ) -> np.ndarray:
    """Return decoded frames ``[N, n_steps, 256, 256, 3]`` uint8."""
    out = np.empty((len(latents), n_steps, SIZE, SIZE, 3), dtype=np.uint8)
    model.eval()
    channels = int(codec.channels)
    hw = int(codec.hw)
    for b in range(len(latents)):
        gt = latents[b:b + 1].to(device)
        state_seq = torch.empty((1, 13, channels, hw, hw), device=device)
        state_seq[:, :3] = gt[:, :3]
        for p in range(n_steps):
            m = SUPERVISE_START + p
            length = min(m, 7)
            hist = state_seq[:, m - length:m]
            act = actions[b:b + 1, m - length:m].to(device)
            pred = model(hist, act)
            image = codec.decode(pred).float().clamp(0.0, 1.0)
            arr = (image[0].permute(1, 2, 0).cpu().numpy() * 255.0).round()
            out[b, p] = np.clip(arr, 0, 255).astype(np.uint8)
            state_seq[:, m] = codec.encode(image)
    return out


@torch.no_grad()
def _handoff_frames_subset(giver_model, giver_codec, receiver_model,
                           receiver_codec, giver_latents, receiver_latents,
                           actions, *, n_steps: int = 10,
                           device: str = "cuda"):
    n = len(giver_latents)
    giver_frames = np.empty((n, SIZE, SIZE, 3), dtype=np.uint8)
    recv_frames = np.empty((n, n_steps, SIZE, SIZE, 3), dtype=np.uint8)
    channels = int(receiver_codec.channels)
    hw = int(receiver_codec.hw)
    for b in range(n):
        gz = giver_latents[b:b + 1].to(device)
        # Giver predicts t=3 from frames 0..2 and actions 0..2.
        pred3 = giver_model(gz[:, :3], actions[b:b + 1, :3].to(device))
        image3 = giver_codec.decode(pred3).float().clamp(0.0, 1.0)
        arr3 = (image3[0].permute(1, 2, 0).cpu().numpy() * 255.0).round()
        giver_frames[b] = np.clip(arr3, 0, 255).astype(np.uint8)
        rz = receiver_latents[b:b + 1].to(device)
        state_seq = torch.empty((1, 13, channels, hw, hw), device=device)
        state_seq[:, :3] = rz[:, :3]
        state_seq[:, 3] = receiver_codec.encode(image3)
        for p in range(1, n_steps):
            m = SUPERVISE_START + p
            length = min(m, 7)
            hist = state_seq[:, m - length:m]
            act = actions[b:b + 1, m - length:m].to(device)
            pred = receiver_model(hist, act)
            image = receiver_codec.decode(pred).float().clamp(0.0, 1.0)
            arr = (image[0].permute(1, 2, 0).cpu().numpy() * 255.0).round()
            recv_frames[b, p] = np.clip(arr, 0, 255).astype(np.uint8)
            state_seq[:, m] = receiver_codec.encode(image)
        # p=0 (t=3) continuation frame is not produced by receiver; mirror t=4
        recv_frames[b, 0] = recv_frames[b, 1]
    return giver_frames, recv_frames


def run_qualitative(root: Path | str | None = None,
                    pusht_root: Path | str | None = None,
                    seed: int = SEED, device: str = "cuda") -> dict[str, Any]:
    root_path, artifacts, pusht_path = setup_paths(root, pusht_root)
    data = PushTData(pusht_path)
    split, plans = get_plans(data, artifacts)
    action_stats = get_action_stats(data, split, artifacts)
    val_plan = plans["val"]
    episodes = [int(item["episode"]) for item in val_plan]
    actions = data.normalise_actions(
        data.macro_actions_raw(val_plan, 12), action_stats)
    # Pick 3 clips with largest T-block displacement + rotation over t=3..12.
    scores = []
    for idx, item in enumerate(val_plan):
        ep, start = int(item["episode"]), int(item["start"])
        indices = [start + k * FRAMESKIP for k in range(VAL_FRAMES)]
        states = data.states[ep, indices].numpy()
        disp = float(np.linalg.norm(states[12, 2:4] - states[3, 2:4]))
        dangle = float(abs((states[12, 4] - states[3, 4] + np.pi)
                           % (2 * np.pi) - np.pi))
        score = disp + 50.0 * dangle
        scores.append((score, disp, dangle, idx))
    scores.sort(reverse=True)
    chosen_indices = [item[3] for item in scores[:3]]
    chosen_plan = [val_plan[i] for i in chosen_indices]
    log(f"qualitative clips: {[(val_plan[i]['episode'], val_plan[i]['start']) for i in chosen_indices]}")

    subset_pixels = data.load_pixels(chosen_plan)
    out_dir = artifacts / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_clips = []

    # Build codecs/predictors and decoder states.
    codec_objs, base_states, models, sigmas, latents = {}, {}, {}, {}, {}
    decoder_states = {}
    for codec_name in CODECS:
        codec, base_state, model, sigma = _setup_codec_and_f0(
            artifacts, codec_name, seed, device)
        codec_objs[codec_name] = codec
        base_states[codec_name] = base_state
        models[codec_name] = model
        sigmas[codec_name] = sigma
        decoder_states.update(_load_decoder_states(
            artifacts, codec_name, int(codec.channels), int(codec.hw), seed))
        latents[codec_name] = encode_clips(subset_pixels, codec)

    for local_idx, item in enumerate(chosen_plan):
        ep, start = int(item["episode"]), int(item["start"])
        clip_dir = out_dir / f"clip_{local_idx:02d}_ep{ep}"
        clip_dir.mkdir(parents=True, exist_ok=True)
        # GT frames t=0..12
        for k in range(VAL_FRAMES):
            cv2.imwrite(str(clip_dir / f"gt_t{k:02d}.png"),
                        cv2.cvtColor(subset_pixels[local_idx, k],
                                     cv2.COLOR_RGB2BGR))
        meta = {
            "schema_version": 1,
            "episode": ep,
            "start": start,
            "frameskip": FRAMESKIP,
            "size": SIZE,
            "selection": {"score": scores[local_idx][0],
                          "block_displacement_px_state_units":
                              scores[local_idx][1],
                          "block_angle_delta_rad": scores[local_idx][2]},
            "states": data.states[ep, [start + k * FRAMESKIP
                                       for k in range(VAL_FRAMES)]].tolist(),
            "files": {},
        }
        # Same-model frames for both codecs, arms D0/D1/D2.
        for codec_name in CODECS:
            for arm in ("d0", "d1", "d2"):
                _set_decoder_for_arm(codec_objs[codec_name], codec_name,
                                     arm, base_states[codec_name],
                                     decoder_states)
                frames = _rollout_frames(
                    models[codec_name], codec_objs[codec_name],
                    latents[codec_name][local_idx:local_idx + 1],
                    actions[local_idx:local_idx + 1], n_steps=10,
                    device=device)[0]
                names = []
                for p in range(10):
                    t = SUPERVISE_START + p
                    name = f"same_{codec_name}_{arm}_t{t:02d}.png"
                    cv2.imwrite(str(clip_dir / name),
                                cv2.cvtColor(frames[p], cv2.COLOR_RGB2BGR))
                    names.append(name)
                meta["files"][f"same_{codec_name}_{arm}"] = names
        # P1 handoff DINOv2-S -> SigLIP2-L for giver arms D0/D1/D2.
        for arm in ("d0", "d1", "d2"):
            _set_decoder_for_arm(codec_objs["dinov2s"], "dinov2s", arm,
                                 base_states["dinov2s"], decoder_states)
            _set_decoder_for_arm(codec_objs["siglip2l"], "siglip2l", "d0",
                                 base_states["siglip2l"], decoder_states)
            giver_frames, recv_frames = _handoff_frames_subset(
                models["dinov2s"], codec_objs["dinov2s"],
                models["siglip2l"], codec_objs["siglip2l"],
                latents["dinov2s"][local_idx:local_idx + 1],
                latents["siglip2l"][local_idx:local_idx + 1],
                actions[local_idx:local_idx + 1], n_steps=10,
                device=device)
            name3 = f"handoff_p1_{arm}_dinov2s_to_siglip2l_t03.png"
            cv2.imwrite(str(clip_dir / name3),
                        cv2.cvtColor(giver_frames[0], cv2.COLOR_RGB2BGR))
            names = [name3]
            for p in range(1, 10):
                t = SUPERVISE_START + p
                name = f"handoff_p1_{arm}_dinov2s_to_siglip2l_t{t:02d}.png"
                cv2.imwrite(str(clip_dir / name),
                            cv2.cvtColor(recv_frames[0, p],
                                         cv2.COLOR_RGB2BGR))
                names.append(name)
            meta["files"][f"handoff_p1_{arm}_dinov2s_to_siglip2l"] = names
        save_json(clip_dir / "meta.json", meta)
        summary_clips.append({
            "clip_dir": str(clip_dir),
            "episode": ep, "start": start,
            "selection": meta["selection"],
        })
        log(f"exported {clip_dir}")

    save_json(out_dir / "summary.json", {
        "schema_version": 1,
        "phase": "phase3-qualitative",
        "seed": int(seed),
        "clips": summary_clips,
        "files_note": (
            "GT frames t=0..12; same-model rollouts t=3..12 for D0/D1/D2 "
            "and both codecs; P1 DINOv2-S->SigLIP2-L handoff frames for "
            "giver D0/D1/D2 (t=3 giver output, t=4..12 receiver)"),
    })
    for codec_name in CODECS:
        codec_objs[codec_name].to_cpu()
    del codec_objs, models, latents, subset_pixels
    clear_cuda()
    return {"clips": summary_clips}


__all__ = ["run_handoff", "run_qualitative", "run_rollout"]
