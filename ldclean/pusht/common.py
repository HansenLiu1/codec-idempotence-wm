"""Shared mechanics for the Push-T pipeline (no CLEVRER coupling)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import torch

from ..codecs.raev2 import build as build_codec_base
from ..util import read_json, write_json
from .config import (
    CODECS, DEFAULT_EXTERNAL, DEFAULT_PUSHT_ROOT, DEFAULT_ROOT, SEED, SIZE,
)
from .data import PushTData


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[pusht {stamp}] {message}", flush=True)


def build_codec(codec_name: str, device: str = "cuda",
                resolution: int = SIZE):
    return build_codec_base(codec_name, dict(DEFAULT_EXTERNAL),
                            device=device, resolution=resolution)


def setup_paths(root: Path | str | None = None,
                pusht_root: Path | str | None = None
                ) -> tuple[Path, Path, Path]:
    root_path = Path(root) if root is not None else DEFAULT_ROOT
    pusht_path = (Path(pusht_root) if pusht_root is not None
                  else DEFAULT_PUSHT_ROOT)
    artifacts = root_path / "artifacts_pusht"
    artifacts.mkdir(parents=True, exist_ok=True)
    (root_path / "runs_pusht").mkdir(parents=True, exist_ok=True)
    return root_path, artifacts, pusht_path


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)


def load_audit_summary(artifacts: Path) -> dict[str, Any] | None:
    path = artifacts / "audit" / "summary.json"
    if path.is_file():
        return read_json(path)
    return None


def get_action_stats(data: PushTData, split: Mapping[str, Any],
                     artifacts: Path, *, recompute: bool = False
                     ) -> dict[str, Any]:
    audit = None if recompute else load_audit_summary(artifacts)
    if audit and isinstance(audit.get("action_stats"), dict):
        stats = dict(audit["action_stats"])
        if "action_mean" in stats and "action_std" in stats:
            return stats
    stats = data.action_stats(split["train_episodes"])
    save_json(artifacts / "audit" / "action_stats.json", stats)
    return stats


def get_plans(data: PushTData, artifacts: Path | None = None
              ) -> tuple[dict[str, Any], dict[str, Any]]:
    split = data.build_split()
    plans = data.make_plans(split)
    if artifacts is not None:
        audit = load_audit_summary(artifacts)
        if audit is not None:
            recorded = audit.get("plans", {}).get("hashes", {})
            for key, value in plans["hashes"].items():
                if key in recorded and recorded[key] != value:
                    raise RuntimeError(
                        f"Push-T plan hash mismatch for {key}: recomputed "
                        f"{value} != recorded {recorded[key]}")
        else:
            save_json(artifacts / "audit" / "plans_hashes.json", {
                "split": {k: split[k] for k in (
                    "split_seed", "min_episode_len", "train_count",
                    "val_count", "ignored_count", "train_sha256",
                    "val_sha256", "split_sha256")},
                "hashes": plans["hashes"],
                "counts": {
                    "f0_train": len(plans["f0_train"]),
                    "decoder_train": len(plans["decoder_train"]),
                    "sigma": len(plans["sigma"]),
                    "val": len(plans["val"]),
                },
                "val_plan": plans["val"],
            })
    return split, plans


def base_decoder_state(codec) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone()
            for key, value in codec.model.decoder.state_dict().items()}


def set_decoder_state(codec, state: Mapping[str, torch.Tensor] | None
                      ) -> None:
    if state is None:
        return
    decoder = codec.model.decoder
    current = decoder.state_dict()
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    if missing or unexpected:
        raise RuntimeError(
            f"decoder state mismatch: missing {missing[:4]}, "
            f"unexpected {unexpected[:4]}")
    decoder.load_state_dict(
        {key: value.to(device=current[key].device, dtype=current[key].dtype)
         for key, value in state.items()}, strict=True)


def decoder_checkpoint_state(path: Path, codec_name: str, channels: int,
                             hw: int, role: str
                             ) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("codec") != codec_name:
        raise RuntimeError(
            f"{role} decoder {path} codec {state.get('codec')} != {codec_name}")
    if int(state.get("channels", -1)) != int(channels):
        raise RuntimeError(
            f"{role} decoder channels {state.get('channels')} != {channels}")
    if int(state.get("hw", -1)) != int(hw):
        raise RuntimeError(
            f"{role} decoder hw {state.get('hw')} != {hw}")
    return state["decoder"]


def f0_checkpoint_path(artifacts: Path, codec_name: str,
                       seed: int = SEED) -> Path:
    return artifacts / "f_nmse" / codec_name / f"seed-{seed}" / "final.pt"


def decoder_checkpoint_path(artifacts: Path, kind: str, codec_name: str,
                            seed: int = SEED) -> Path:
    directory = "decoder_recon" if kind == "d1" else "decoder_idem"
    return artifacts / directory / codec_name / f"seed-{seed}" / "final.pt"


def clear_cuda() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "base_decoder_state", "build_codec", "clear_cuda",
    "decoder_checkpoint_path", "decoder_checkpoint_state",
    "f0_checkpoint_path", "get_action_stats", "get_plans", "load_audit_summary",
    "log", "save_json", "set_decoder_state", "setup_paths",
]
