"""Fine-tune decoder G with L1 plus frozen AlexNet LPIPS (D3)."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import decoder

EXPERIMENT = "decoder_perc"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return decoder.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
