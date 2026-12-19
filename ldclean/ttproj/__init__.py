"""Inference-time test-time projection baselines (TT-Pixel / TT-Latent).

The package is intentionally isolated from the formal CLEVRER runners and
writes every new artifact under ``artifacts_ttproj/``.  It only reads the
frozen formal F0 / decoder checkpoints and the fixed formal validation plan.
"""

from .config import CODECS, METHODS, SEED

__all__ = ["CODECS", "METHODS", "SEED"]
