"""Fixed constants and path defaults for the Push-T clean-room pipeline."""

from __future__ import annotations

import os
from pathlib import Path

CODECS = ("dinov2s", "siglip2l")

SEED = 20261203
SPLIT_SEED = 20261203
VAL_EPISODES = 256
MIN_EPISODE_LEN = 61

FRAMES = 8
VAL_FRAMES = 13
FRAMESKIP = 5
SIZE = 256
LATENT_HW = 16
CONTEXT_FRAMES = 7
SUPERVISE_START = 3
SUPERVISE_POSITIONS = 5
ACTION_DIM = 10
MAX_ACTION_BLOCKS = 12

F0_CLIP_SEED = 20261203
F0_CLIPS = 29051
F0_EPOCHS = 3
F0_BATCH = 32
F0_STAGE_STEPS = 50
F0_LR = 6e-4
F0_WARMUP_FRAC = 0.05
F0_GRAD_CLIP = 1.0
F0_MICRO_BATCH = 32

DECODER_CLIP_SEED = 20261204
DECODER_CLIPS = 1000
DECODER_EPOCHS = 3
DECODER_BATCH = 32
DECODER_LR = 3e-5
DECODER_WARMUP = 50
DECODER_WD = 0.01
DECODER_GRAD_CLIP = 1.0

SIGMA_CLIP_SEED = 20261205
SIGMA_CLIPS = 256
VAL_START_SEED = 20261206
ACTION_SHUFFLE_SEED = 20261207

BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 0

PROTOCOLS = ("p1_d0", "p1_d1", "p1_d2", "p2_d2", "p3_d1")
PROTOCOL_ARMS = {
    "p1_d0": ("d0", "d0"),
    "p1_d1": ("d1", "d0"),
    "p1_d2": ("d2", "d0"),
    "p2_d2": ("d2", "d2"),
    "p3_d1": ("d1", "d1"),
}

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _env_or(name: str, default: Path | str) -> str:
    value = os.environ.get(name)
    return value if value else str(default)


DEFAULT_ROOT = Path(_env_or("LATENTDYNAMICS_ROOT", PACKAGE_ROOT))
DEFAULT_PUSHT_ROOT = Path(_env_or(
    "PUSHT_ROOT", PACKAGE_ROOT / "data" / "pusht_noise"))
_ASSETS = _env_or("LATENTDYNAMICS_ASSETS", PACKAGE_ROOT / "data" / "assets")
_DINOV3_ROOT = _env_or(
    "DINOV3_ROOT", Path(_ASSETS) / "RAE" / "raev2_dinov3l_k7_general_codec")

# External asset roots: environment variables override the recommended
# ``data/`` layout under the repository root (see docs/assets.md).
DEFAULT_EXTERNAL = {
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
}


def artifact_dir(root: Path) -> Path:
    return Path(root) / "artifacts_pusht"


def run_dir(root: Path) -> Path:
    return Path(root) / "runs_pusht"
