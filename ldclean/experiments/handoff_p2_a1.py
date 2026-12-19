"""P2 handoff where both sides use their own a1 decoder."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import handoff

EXPERIMENT = "handoff_p2_a1"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return handoff.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
