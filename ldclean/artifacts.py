"""Produced artifacts: path resolution and cheap on-disk validation."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .catalog import ArtifactSpec
from .config import RunConfig
from .util import expand_template


@dataclass(frozen=True)
class ArtifactInstance:
    spec: ArtifactSpec
    selector: dict[str, str]
    path: Path

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def key(self) -> str:
        return artifact_key(self.spec, self.selector)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    status: str
    message: str
    size_bytes: int | None = None
    mtime: str | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
        }
        if self.size_bytes is not None:
            payload["size_bytes"] = self.size_bytes
        if self.mtime is not None:
            payload["mtime"] = self.mtime
        if self.sha256 is not None:
            payload["sha256"] = self.sha256
        return payload


def artifact_key(spec: ArtifactSpec, selector: Mapping[str, str]) -> str:
    parts = ",".join(f"{dim}={selector[dim]}" for dim in spec.dimensions)
    return f"{spec.id}[{parts}]" if parts else spec.id


def resolve_artifact(spec: ArtifactSpec, selector: Mapping[str, str],
                     config: RunConfig) -> ArtifactInstance:
    missing = [dim for dim in spec.dimensions if dim not in selector]
    if missing:
        raise ValueError(
            f"artifact {spec.id!r} needs dimensions {missing}; "
            f"got {sorted(selector)}")
    dims = {dim: str(selector[dim]) for dim in spec.dimensions}
    values = config.template_values(dims)
    rendered = expand_template(spec.path, values)
    path = Path(rendered)
    if not path.is_absolute():
        path = config.paths.runs / path
    return ArtifactInstance(spec=spec, selector=dims, path=path.resolve())


def _torch_header(path: Path) -> tuple[bool, str]:
    """Check a torch checkpoint without importing torch.

    ``torch.save`` writes either a zip archive (new format) or a pickle
    stream (legacy).  We only need to know that the file is one of those and
    that the zip central directory is readable.
    """
    with path.open("rb") as handle:
        magic = handle.read(4)
    if magic.startswith(b"PK"):
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        except (OSError, zipfile.BadZipFile) as error:
            return False, f"invalid zip container: {error}"
        if not names:
            return False, "empty zip container"
        return True, f"zip checkpoint ({len(names)} members)"
    if magic.startswith(b"\x80"):
        return True, "legacy pickle checkpoint"
    return False, f"unexpected magic {magic!r}"


def validate_artifact(instance: ArtifactInstance, *,
                      check_content: bool = True) -> ValidationResult:
    spec = instance.spec
    path = instance.path
    if not path.exists():
        return ValidationResult(False, "missing", f"not found: {path}")
    stat = path.stat()
    size = stat.st_size if path.is_file() else None
    mtime = stat.st_mtime
    from datetime import datetime
    mtime_iso = datetime.fromtimestamp(mtime).astimezone().isoformat(
        timespec="seconds")
    if spec.kind == "dir":
        if not path.is_dir():
            return ValidationResult(False, "error", f"not a directory: {path}",
                                    size, mtime_iso)
        return ValidationResult(True, "ok", "directory exists", size, mtime_iso)
    if not path.is_file():
        return ValidationResult(False, "error", f"not a file: {path}",
                                size, mtime_iso)
    if size is not None and size < spec.min_bytes:
        return ValidationResult(
            False, "error",
            f"file too small: {size} bytes < {spec.min_bytes}",
            size, mtime_iso)
    if not check_content:
        return ValidationResult(True, "ok", "file exists", size, mtime_iso)
    if spec.kind == "json":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            return ValidationResult(False, "error",
                                    f"invalid JSON: {error}", size, mtime_iso)
        if spec.expect == "dict" and not isinstance(value, dict):
            return ValidationResult(False, "error", "JSON is not an object",
                                    size, mtime_iso)
        if spec.expect == "list" and not isinstance(value, list):
            return ValidationResult(False, "error", "JSON is not a list",
                                    size, mtime_iso)
        if isinstance(value, dict):
            missing = [key for key in spec.required_keys if key not in value]
            if missing:
                return ValidationResult(
                    False, "error", f"JSON missing keys {missing}",
                    size, mtime_iso)
        return ValidationResult(True, "ok", "valid JSON", size, mtime_iso)
    if spec.kind == "torch_checkpoint":
        ok, message = _torch_header(path)
        return ValidationResult(ok, "ok" if ok else "error", message,
                                size, mtime_iso)
    if spec.kind == "file":
        return ValidationResult(True, "ok", "file exists", size, mtime_iso)
    return ValidationResult(False, "error", f"unknown artifact kind {spec.kind!r}",
                            size, mtime_iso)


__all__ = [
    "ArtifactInstance",
    "ValidationResult",
    "artifact_key",
    "resolve_artifact",
    "validate_artifact",
]
