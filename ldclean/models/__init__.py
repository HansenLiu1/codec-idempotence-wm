"""Clean-room model definitions."""

from __future__ import annotations

from .predictor import (
    CONTEXT_FRAMES,
    FRAMES,
    LATENT_HW,
    POSITIONS,
    SUPERVISE_END,
    SUPERVISE_START,
    Predictor,
    frame_causal_mask,
)

__all__ = [
    "CONTEXT_FRAMES",
    "FRAMES",
    "LATENT_HW",
    "POSITIONS",
    "SUPERVISE_END",
    "SUPERVISE_START",
    "Predictor",
    "frame_causal_mask",
]
