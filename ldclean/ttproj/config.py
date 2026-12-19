"""Fixed constants and path defaults for the CLEVRER TT-projection study."""

from __future__ import annotations

import os
from pathlib import Path

CODECS = ("dinov2s", "dinov3l", "siglip2l")
METHODS = ("tt_pixel", "tt_latent")
HANDOFF_METHODS = {
    "tt_pixel": "p1_tt_pixel",
    "tt_latent": "p1_tt_latent",
}

SEED = 20261203
EVAL_SEED = 20261128
STRIDE = 4
SIZE = 256
CLIPS = 256
VIDEOS = 86
ENTRY_MASKED = 234
POSITIONS = 5
PLAN_SHA256 = (
    "72d1e7e71f519744d723137f171c44253c"
    "93cc6a70d5a2f0df69f5d0fc216adb"
)

BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 0

K_MAIN = 10
ALPHA = 1.0
CALIB_CLIPS = 16
CALIB_LRS = {
    "tt_pixel": (0.005, 0.01, 0.02),
    "tt_latent": (0.01, 0.03, 0.05, 0.1),
}
CALIB_STEPS = (5, 10, 20)
PSNR_GUARD_DB = 2.0

# Micro-batch defaults keep the 1024-channel decoders/encoders within 32 GB.
DEFAULT_MICRO_BATCH = {
    "dinov2s": 16,
    "dinov3l": 8,
    "siglip2l": 8,
}

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _env_or(name: str, default: Path | str) -> str:
    value = os.environ.get(name)
    return value if value else str(default)


DEFAULT_ROOT = Path(_env_or("LATENTDYNAMICS_ROOT", PACKAGE_ROOT))
DEFAULT_CLEVRER_ROOT = _env_or(
    "CLEVRER_ROOT", PACKAGE_ROOT / "data" / "CLEVRER")
_ASSETS = _env_or("LATENTDYNAMICS_ASSETS", PACKAGE_ROOT / "data" / "assets")
_DINOV3_ROOT = _env_or(
    "DINOV3_ROOT", Path(_ASSETS) / "RAE" / "raev2_dinov3l_k7_general_codec")

# External asset roots: environment variables override the recommended
# ``data/`` layout under the repository root (see docs/assets.md).
DEFAULT_EXTERNAL = {
    "clevrer_root": DEFAULT_CLEVRER_ROOT,
    "assets": _ASSETS,
    "raev2_src": _env_or("RAEV2_SRC", Path(_ASSETS) / "RAEv2" / "src"),
    "raev2_decoder_config": _env_or(
        "RAEV2_DECODER_CONFIG",
        Path(_ASSETS) / "RAEv2" / "configs" / "decoder" / "ViTXL"),
    "dinov2_hub": _env_or("DINOV2_HUB", Path(_ASSETS) / "DINOv2" / "hub"),
    "dinov2_weights": _env_or(
        "DINOV2_WEIGHTS",
        Path(_ASSETS) / "DINOv2" / "dinov2_vits14_reg4_pretrain.pth"),
    "dinov3_root": _DINOV3_ROOT,
    "dinov3_weights": _env_or(
        "DINOV3_WEIGHTS",
        Path(_DINOV3_ROOT) / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    "siglip2_hf_cache": _env_or(
        "SIGLIP2_HF_CACHE", Path(_ASSETS) / "SigLIP2" / "hf_cache"),
    "alexnet_weights": _env_or(
        "ALEXNET_LPIPS_WEIGHTS",
        PACKAGE_ROOT / "ldclean" / "training" / "weights" / "alexnet.pt"),
}


def validate_codecs(codecs) -> tuple[str, ...]:
    values = tuple(codecs)
    unknown = [item for item in values if item not in CODECS]
    if unknown:
        raise ValueError(f"unknown codec(s) {unknown}; expected {list(CODECS)}")
    return values


def validate_methods(methods) -> tuple[str, ...]:
    values = tuple(methods)
    unknown = [item for item in values if item not in METHODS]
    if unknown:
        raise ValueError(f"unknown method(s) {unknown}; expected {list(METHODS)}")
    return values


def formal_artifacts(root: Path) -> Path:
    return Path(root) / "artifacts"


def ttproj_artifacts(root: Path) -> Path:
    return Path(root) / "artifacts_ttproj"


def runs_dir(root: Path) -> Path:
    return Path(root) / "runs_ttproj"


def f0_checkpoint(root: Path, codec: str, seed: int = SEED) -> Path:
    return formal_artifacts(root) / "f_nmse" / codec / f"seed-{seed}" / "final.pt"


def decoder_checkpoint(root: Path, arm: str, codec: str,
                       seed: int = SEED) -> Path:
    if arm not in ("decoder_recon", "decoder_idem"):
        raise ValueError(f"unsupported decoder arm {arm!r}")
    return formal_artifacts(root) / arm / codec / f"seed-{seed}" / "final.pt"


def calibration_path(root: Path) -> Path:
    return ttproj_artifacts(root) / "calibration_16clips.json"


def calibration_state_path(root: Path) -> Path:
    return runs_dir(root) / "calibration_state.json"


def latency_path(root: Path) -> Path:
    return ttproj_artifacts(root) / "latency.json"


def rollout_metrics_path(root: Path, method: str, codec: str,
                         seed: int = SEED) -> Path:
    return (ttproj_artifacts(root) / "rollout" / method / codec
            / f"seed-{seed}" / "metrics.json")


def handoff_pair_dir(root: Path, method: str, giver: str,
                     receiver: str, seed: int = SEED) -> Path:
    if method not in HANDOFF_METHODS:
        raise ValueError(f"unknown method {method!r}")
    return (ttproj_artifacts(root) / "handoff" / HANDOFF_METHODS[method]
            / f"{giver}__to__{receiver}" / f"seed-{seed}")


def handoff_metrics_path(root: Path, method: str, giver: str,
                         receiver: str, seed: int = SEED) -> Path:
    return handoff_pair_dir(root, method, giver, receiver, seed) / "metrics.json"


def handoff_method_summary_path(root: Path, method: str) -> Path:
    return (ttproj_artifacts(root) / "handoff" / HANDOFF_METHODS[method]
            / "summary.json")


def qualitative_dir(root: Path) -> Path:
    return ttproj_artifacts(root) / "qualitative"


def summary_table_path(root: Path) -> Path:
    return ttproj_artifacts(root) / "summary_table.json"


__all__ = [
    "ALPHA",
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "CALIB_CLIPS",
    "CALIB_LRS",
    "CALIB_STEPS",
    "CLIPS",
    "CODECS",
    "DEFAULT_CLEVRER_ROOT",
    "DEFAULT_EXTERNAL",
    "DEFAULT_MICRO_BATCH",
    "DEFAULT_ROOT",
    "ENTRY_MASKED",
    "EVAL_SEED",
    "HANDOFF_METHODS",
    "K_MAIN",
    "METHODS",
    "PLAN_SHA256",
    "POSITIONS",
    "PSNR_GUARD_DB",
    "SEED",
    "SIZE",
    "STRIDE",
    "VIDEOS",
    "calibration_path",
    "calibration_state_path",
    "decoder_checkpoint",
    "f0_checkpoint",
    "formal_artifacts",
    "handoff_method_summary_path",
    "handoff_metrics_path",
    "handoff_pair_dir",
    "latency_path",
    "qualitative_dir",
    "rollout_metrics_path",
    "runs_dir",
    "summary_table_path",
    "ttproj_artifacts",
    "validate_codecs",
    "validate_methods",
]
