"""Exception hierarchy for the clean-room runner."""

from __future__ import annotations


class CleanroomError(Exception):
    """Base class for all clean-room errors."""


class ConfigError(CleanroomError):
    """The run configuration is invalid."""


class CatalogError(CleanroomError):
    """The experiment/asset catalog is invalid."""


class CheckError(CleanroomError):
    """Startup self-check failed in a fatal way."""


class PlanError(CleanroomError):
    """The selected experiments cannot be planned."""


class ExecutionError(CleanroomError):
    """A selected experiment failed to execute."""


__all__ = [
    "CatalogError",
    "CheckError",
    "CleanroomError",
    "ConfigError",
    "ExecutionError",
    "PlanError",
]
