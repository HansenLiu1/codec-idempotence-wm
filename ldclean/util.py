"""Small, dependency-free helpers shared by the clean-room package."""

from __future__ import annotations

import hashlib
import json
import os
import re
import string
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

_ENV_REF = re.compile(r"\$\{([^}]+)\}")


def now_iso() -> str:
    """Local timezone ISO-8601 timestamp with second precision."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def write_json(path: Path, value: Any, *, indent: int = 2) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=indent,
                                sort_keys=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def format_bytes(count: float | None) -> str:
    if count is None:
        return "-"
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TiB"


def template_fields(template: str) -> list[str]:
    """Return the top-level field names used by ``str.format``."""
    fields: list[str] = []
    for _, field, _, _ in string.Formatter().parse(template):
        if field is None:
            continue
        name = field.split("!", 1)[0].split(":", 1)[0]
        fields.append(name)
    return fields


def expand_template(template: str, values: Mapping[str, Any]) -> str:
    """Format ``template`` and fail with a readable message on missing keys."""
    try:
        return template.format(**values)
    except KeyError as error:
        missing = error.args[0]
        raise ValueError(
            f"unresolved template field {missing!r} in {template!r}") from error
    except (AttributeError, IndexError, ValueError) as error:
        raise ValueError(f"invalid template {template!r}: {error}") from error


def expand_env_refs(text: str, environ: Mapping[str, str] | None = None,
                    *, strict: bool = True) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` references.

    ``strict=False`` leaves unresolved references untouched.
    """
    env = os.environ if environ is None else environ

    def replace(match: re.Match[str]) -> str:
        body = match.group(1)
        if ":-" in body:
            name, default = body.split(":-", 1)
        else:
            name, default = body, None
        if name in env and env[name] != "":
            return env[name]
        if default is not None:
            return default
        if strict:
            raise KeyError(f"environment variable {name!r} is not set")
        return match.group(0)

    return _ENV_REF.sub(replace, text)


def resolve_external_paths(values: Mapping[str, Any],
                           environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Resolve env refs and inter-key references in an ``external`` map."""
    resolved: dict[str, str] = {}
    pending: dict[str, str] = {}
    for key, value in values.items():
        if not isinstance(value, str):
            raise TypeError(f"external path {key!r} must be a string")
        pending[key] = expand_env_refs(value, environ, strict=False)

    # Fixed-point substitution: each pass can resolve more {key} references.
    for _ in range(16):
        progressed = False
        for key, value in list(pending.items()):
            if key in resolved:
                continue
            refs = set(template_fields(value))
            if refs <= set(resolved):
                resolved[key] = expand_template(value, resolved)
                pending.pop(key)
                progressed = True
        if not pending or not progressed:
            break
    if pending:
        unresolved = ", ".join(f"{k}={v!r}" for k, v in pending.items())
        raise ValueError(f"unresolved external paths: {unresolved}")
    return resolved


def human_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    """Render a compact fixed-width table (used by the CLI)."""
    rows = [[str(cell) for cell in row] for row in rows]
    headers = [str(h) for h in headers]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i >= len(widths):
                widths.append(len(cell))
            else:
                widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[i])
                               for i, cell in enumerate(row)))
    return "\n".join(lines)


__all__ = [
    "canonical_json",
    "expand_env_refs",
    "expand_template",
    "format_bytes",
    "human_table",
    "now_iso",
    "read_json",
    "resolve_external_paths",
    "sha256_file",
    "sha256_text",
    "template_fields",
    "write_json",
    "write_text",
]
