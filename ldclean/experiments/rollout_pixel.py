"""Five-step pixel-feedback rollout through the frozen codec."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import rollout

EXPERIMENT = "rollout_pixel"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return rollout.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
