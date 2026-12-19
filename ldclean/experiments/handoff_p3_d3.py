"""P3 handoff where both sides use their own D3 perceptual decoder."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import handoff

EXPERIMENT = "handoff_p3_d3"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return handoff.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
