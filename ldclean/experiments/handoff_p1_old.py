"""P1 handoff with the original decoders (baseline)."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import handoff

EXPERIMENT = "handoff_p1_old"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return handoff.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
