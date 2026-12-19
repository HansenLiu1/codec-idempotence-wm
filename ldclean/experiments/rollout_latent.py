"""Five-step free rollout with direct latent write-back."""

from __future__ import annotations

from typing import Any

from ..runner import RunnerContext
from . import rollout

EXPERIMENT = "rollout_latent"


def run(ctx: RunnerContext) -> dict[str, Any]:
    return rollout.run(ctx, EXPERIMENT)


__all__ = ["EXPERIMENT", "run"]
