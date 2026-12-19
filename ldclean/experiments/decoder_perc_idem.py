"""Fine-tune decoder G with L1, frozen AlexNet LPIPS and idempotence (D4)."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import decoder

EXPERIMENT = "decoder_perc_idem"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return decoder.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
