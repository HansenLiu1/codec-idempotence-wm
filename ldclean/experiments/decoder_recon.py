"""Fine-tune decoder G with reconstruction loss only (a0 control)."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import decoder

EXPERIMENT = "decoder_recon"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return decoder.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
