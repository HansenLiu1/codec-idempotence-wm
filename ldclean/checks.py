"""Startup self-check: validate the environment, external data and assets.

The check is deliberately cheap and dependency-light.  It never imports torch
or transformers; package presence is resolved with ``importlib`` metadata, and
checkpoints are inspected as zip/pickle containers only.
"""

from __future__ import annotations

import glob
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .artifacts import _torch_header
from .catalog import AssetSpec, Catalog
from .config import RunConfig
from .util import format_bytes, human_table, now_iso, sha256_file

_OK = "ok"
_WARN = "warn"
_ERROR = "error"
_SKIP = "skip"


@dataclass
class CheckItem:
    id: str
    kind: str
    status: str
    message: str = ""
    path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
        }
        if self.path:
            payload["path"] = self.path
        if self.details:
            payload["details"] = self.details
        if self.elapsed_ms:
            payload["elapsed_ms"] = round(self.elapsed_ms, 2)
        return payload


@dataclass
class CheckReport:
    items: list[CheckItem] = field(default_factory=list)
    started_at: str = field(default_factory=now_iso)
    finished_at: str | None = None
    gpu: dict[str, Any] | None = None

    def add(self, item: CheckItem) -> CheckItem:
        self.items.append(item)
        return item

    def by_id(self) -> dict[str, CheckItem]:
        return {item.id: item for item in self.items}

    def counts(self) -> dict[str, int]:
        counts = {_OK: 0, _WARN: 0, _ERROR: 0, _SKIP: 0}
        for item in self.items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    def ok(self, *, strict: bool = False) -> bool:
        counts = self.counts()
        return not counts.get(_ERROR, 0) and not (
            strict and counts.get(_WARN, 0))

    def finish(self) -> CheckReport:
        self.finished_at = now_iso()
        return self

    def to_dict(self, *, include_items: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "summary": self.counts(),
            "ok": self.ok(),
        }
        if self.gpu is not None:
            payload["gpu"] = self.gpu
        if include_items:
            payload["items"] = [item.to_dict() for item in self.items]
        return payload

    def render(self, *, verbose: bool = False) -> str:
        rows = []
        for item in self.items:
            message = item.message
            if not verbose and len(message) > 96:
                message = message[:93] + "..."
            rows.append([f"[{item.status}]", item.kind, item.id, message])
        table = human_table(["status", "kind", "id", "message"], rows)
        counts = self.counts()
        summary = (f"self-check: {counts.get(_OK, 0)} ok, "
                   f"{counts.get(_WARN, 0)} warn, "
                   f"{counts.get(_ERROR, 0)} error, "
                   f"{counts.get(_SKIP, 0)} skip")
        return f"{table}\n{summary}"

    def asset_lock(self, catalog: Catalog) -> dict[str, Any]:
        assets: dict[str, Any] = {}
        for item in self.items:
            if item.kind not in ("asset", "package", "env", "git"):
                continue
            if item.id not in catalog.assets:
                continue
            payload = {
                "status": item.status,
                "kind": catalog.assets[item.id].kind,
            }
            if item.path:
                payload["path"] = item.path
            payload.update(item.details)
            assets[item.id] = payload
        return {
            "schema_version": 1,
            "generated_at": self.finished_at or now_iso(),
            "assets": assets,
        }


def _timed(item_id: str, kind: str, fn: Any, *,
           path: str | None = None) -> CheckItem:
    started = time.perf_counter()
    try:
        result = fn()
        if isinstance(result, CheckItem):
            result.elapsed_ms = (time.perf_counter() - started) * 1000.0
            if path and not result.path:
                result.path = path
            return result
        raise TypeError(f"check {item_id} returned {type(result).__name__}")
    except Exception as error:  # noqa: BLE001 - report, do not crash
        return CheckItem(item_id, kind, _ERROR, f"{type(error).__name__}: {error}",
                         path=path,
                         elapsed_ms=(time.perf_counter() - started) * 1000.0)


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", value)
    return tuple(int(part) for part in parts[:4])


def _version_ok(actual: str | None, minimum: str | None) -> bool:
    if not minimum:
        return True
    if not actual:
        return False
    return _version_tuple(actual) >= _version_tuple(minimum)


def _stat(path: Path) -> dict[str, Any]:
    info = path.stat()
    return {
        "size_bytes": info.st_size,
        "mtime": datetime.fromtimestamp(info.st_mtime).astimezone().isoformat(
            timespec="seconds"),
    }


def _check_package(spec: AssetSpec) -> CheckItem:
    module = spec.module or spec.path
    if not module:
        return CheckItem(spec.id, "package", _ERROR,
                         "package spec has no module")
    found = importlib.util.find_spec(module)
    if found is None:
        return CheckItem(spec.id, "package", _ERROR,
                         f"python package {module!r} is not installed")
    distribution = spec.distribution or module
    version: str | None = None
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        try:
            version = importlib.metadata.version(module)
        except importlib.metadata.PackageNotFoundError:
            version = None
    if version and spec.min_version and not _version_ok(version, spec.min_version):
        return CheckItem(
            spec.id, "package", _ERROR,
            f"{module} {version} < required {spec.min_version}")
    message = f"{module}" + (f" {version}" if version else " (version unknown)")
    return CheckItem(spec.id, "package", _OK, message,
                     details={"module": module, "version": version,
                              "distribution": distribution})


def _check_env(spec: AssetSpec) -> CheckItem:
    name = spec.path or spec.id
    value = os.environ.get(name)
    if value is None or value == "":
        return CheckItem(spec.id, "env", _WARN,
                         f"environment variable {name!r} is not set",
                         details={"variable": name})
    return CheckItem(spec.id, "env", _OK, f"{name}={value}",
                     details={"variable": name, "value": value})


def _check_git(spec: AssetSpec) -> CheckItem:
    path = Path(spec.path or ".").resolve()
    git_dir = path / ".git"
    if not git_dir.exists():
        return CheckItem(spec.id, "git", _WARN, f"not a git worktree: {path}",
                         path=str(path))
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=8, check=False)
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True, text=True, timeout=8, check=False)
        commit_hash = commit.stdout.strip() if commit.returncode == 0 else None
        is_dirty = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
        return CheckItem(
            spec.id, "git", _OK,
            f"commit {commit_hash or 'unknown'} "
            f"({'dirty' if is_dirty else 'clean' if is_dirty is False else '?'})",
            path=str(path),
            details={"commit": commit_hash, "dirty": is_dirty})
    except (OSError, subprocess.SubprocessError) as error:
        return CheckItem(spec.id, "git", _WARN, f"git check failed: {error}",
                         path=str(path))


def _check_asset(spec: AssetSpec, path: Path | None, *,
                 hash_file: bool) -> CheckItem:
    if spec.kind == "python_package":
        return _check_package(spec)
    if spec.kind == "env":
        return _check_env(spec)
    if spec.kind == "git_repo":
        return _check_git(spec)
    if path is None:
        return CheckItem(spec.id, "asset", _ERROR, "asset has no path")

    if spec.kind == "dir":
        if not path.is_dir():
            return CheckItem(spec.id, "asset", _ERROR, f"missing directory: {path}",
                             path=str(path))
        missing = [child for child in spec.children if not (path / child).exists()]
        if missing:
            return CheckItem(spec.id, "asset", _ERROR,
                             f"missing children: {missing}", path=str(path))
        file_count = sum(1 for item in path.rglob("*") if item.is_file())
        if spec.min_items and file_count < spec.min_items:
            return CheckItem(
                spec.id, "asset", _ERROR,
                f"{file_count} files < required {spec.min_items}",
                path=str(path), details={"file_count": file_count})
        details = {"file_count": file_count}
        if not spec.allow_empty and file_count == 0:
            return CheckItem(spec.id, "asset", _ERROR, "directory is empty",
                             path=str(path), details=details)
        return CheckItem(spec.id, "asset", _OK,
                         f"directory, {file_count} files", path=str(path),
                         details=details)

    if spec.kind in ("file", "torch_checkpoint", "json"):
        if not path.is_file():
            return CheckItem(spec.id, "asset", _ERROR, f"missing file: {path}",
                             path=str(path))
        info = _stat(path)
        if info["size_bytes"] < spec.min_bytes:
            return CheckItem(
                spec.id, "asset", _ERROR,
                f"{format_bytes(info['size_bytes'])} < required "
                f"{format_bytes(spec.min_bytes)}",
                path=str(path), details=info)
        if spec.kind == "torch_checkpoint":
            ok, message = _torch_header(path)
            if not ok:
                return CheckItem(spec.id, "asset", _ERROR, message,
                                 path=str(path), details=info)
        elif spec.kind == "json":
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                return CheckItem(spec.id, "asset", _ERROR,
                                 f"invalid JSON: {error}", path=str(path),
                                 details=info)
            if spec.expect == "dict" and not isinstance(value, dict):
                return CheckItem(spec.id, "asset", _ERROR,
                                 "JSON is not an object", path=str(path),
                                 details=info)
            if spec.expect == "list" and not isinstance(value, list):
                return CheckItem(spec.id, "asset", _ERROR,
                                 "JSON is not a list", path=str(path),
                                 details=info)
            if isinstance(value, dict):
                missing = [key for key in spec.required_keys if key not in value]
                if missing:
                    return CheckItem(spec.id, "asset", _ERROR,
                                     f"JSON missing keys {missing}",
                                     path=str(path), details=info)
            info["json_type"] = type(value).__name__
            if isinstance(value, list):
                info["items"] = len(value)
            elif isinstance(value, dict):
                info["keys"] = len(value)
        details = dict(info)
        if hash_file:
            details["sha256"] = sha256_file(path)
            details["hashed"] = True
        if spec.sha256 and details.get("sha256") and details["sha256"] != spec.sha256:
            return CheckItem(spec.id, "asset", _ERROR,
                             "sha256 mismatch", path=str(path),
                             details=details)
        return CheckItem(spec.id, "asset", _OK,
                         f"{format_bytes(info['size_bytes'])}",
                         path=str(path), details=details)

    if spec.kind in ("file_glob", "json_glob"):
        limit = max(spec.min_items, spec.sample, 1)
        files: list[Path] = []
        for raw in glob.iglob(str(path), recursive=spec.recursive):
            files.append(Path(raw))
            if len(files) >= limit:
                break
        if not files:
            return CheckItem(spec.id, "asset", _ERROR,
                             f"no files match {path}", path=str(path))
        if spec.min_items and len(files) < spec.min_items:
            return CheckItem(
                spec.id, "asset", _ERROR,
                f"{len(files)} files < required {spec.min_items}",
                path=str(path), details={"items": len(files)})
        total_bytes = sum(item.stat().st_size for item in files
                          if item.is_file())
        capped = len(files) >= limit
        details: dict[str, Any] = {
            "items": len(files),
            "total_bytes": total_bytes,
            "count_capped": capped,
        }
        if spec.kind == "json_glob":
            sample = files[:max(1, spec.sample)]
            for item in sample:
                try:
                    value = json.loads(item.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                    return CheckItem(
                        spec.id, "asset", _ERROR,
                        f"invalid JSON sample {item.name}: {error}",
                        path=str(path), details=details)
                if spec.expect == "dict" and not isinstance(value, dict):
                    return CheckItem(
                        spec.id, "asset", _ERROR,
                        f"JSON sample {item.name} is not an object",
                        path=str(path), details=details)
                if isinstance(value, dict):
                    missing = [key for key in spec.required_keys
                               if key not in value]
                    if missing:
                        return CheckItem(
                            spec.id, "asset", _ERROR,
                            f"JSON sample {item.name} missing keys {missing}",
                            path=str(path), details=details)
            details["sample_checked"] = len(sample)
        count_label = f">={len(files)}" if capped else str(len(files))
        return CheckItem(spec.id, "asset", _OK,
                         f"{count_label} files, {format_bytes(total_bytes)}",
                         path=str(path), details=details)

    return CheckItem(spec.id, "asset", _ERROR,
                     f"unknown asset kind {spec.kind!r}", path=str(path))


def _check_paths(config: RunConfig, min_free_gb: float,
                 *, touch: bool = True) -> list[CheckItem]:
    items: list[CheckItem] = []
    for name, path in config.paths.all_dirs().items():
        if touch:
            try:
                path.mkdir(parents=True, exist_ok=True)
                probe = path / f".write-test-{os.getpid()}"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            except OSError as error:
                items.append(CheckItem(f"paths.{name}", "path", _ERROR,
                                       f"not writable: {error}",
                                       path=str(path)))
                continue
        elif not path.exists():
            items.append(CheckItem(
                f"paths.{name}", "path", _WARN,
                "does not exist yet (--no-write; it will be created)",
                path=str(path)))
            continue
        elif not os.access(path, os.W_OK):
            items.append(CheckItem(f"paths.{name}", "path", _ERROR,
                                   "not writable", path=str(path)))
            continue
        try:
            usage = shutil.disk_usage(path)
            free_gb = usage.free / (1024 ** 3)
            details = {
                "free_gb": round(free_gb, 2),
                "total_gb": round(usage.total / (1024 ** 3), 2),
            }
            if free_gb < min_free_gb:
                items.append(CheckItem(
                    f"paths.{name}", "path", _WARN,
                    f"free {free_gb:.1f} GiB < requested {min_free_gb:.1f} GiB",
                    path=str(path), details=details))
            else:
                items.append(CheckItem(
                    f"paths.{name}", "path", _OK,
                    f"writable, {free_gb:.1f} GiB free",
                    path=str(path), details=details))
        except OSError as error:
            items.append(CheckItem(f"paths.{name}", "path", _WARN,
                                   f"disk usage unavailable: {error}",
                                   path=str(path)))
    return items


def _check_gpu(required_gb: float, *, require_gpu: bool) -> tuple[CheckItem, dict[str, Any] | None]:
    hard = bool(require_gpu)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        status = _ERROR if hard else _WARN
        return (CheckItem("gpu", "gpu", status,
                          f"nvidia-smi unavailable: {error}"), None)
    if result.returncode != 0:
        status = _ERROR if hard else _WARN
        message = (result.stderr or result.stdout or "").strip()
        return (CheckItem("gpu", "gpu", status,
                          f"nvidia-smi failed: {message[:200]}"), None)
    devices: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            devices.append({
                "index": int(parts[0]),
                "name": parts[1],
                "total_gb": round(float(parts[2]) / 1024.0, 1),
                "free_gb": round(float(parts[3]) / 1024.0, 1),
            })
        except ValueError:
            continue
    info = {"devices": devices, "required_gb": required_gb}
    if not devices:
        status = _ERROR if hard else _WARN
        return CheckItem("gpu", "gpu", status, "no GPU reported", details=info), info
    best = max(device["free_gb"] for device in devices)
    if required_gb > 0 and best < required_gb:
        status = _ERROR if hard else _WARN
        message = f"max free {best:.1f} GiB < required {required_gb:.1f} GiB"
    else:
        status = _OK
        message = ", ".join(
            f"{device['name']} {device['free_gb']:.1f}/{device['total_gb']:.1f} GiB"
            for device in devices)
    return CheckItem("gpu", "gpu", status, message, details=info), info


def _env_items(config: RunConfig) -> list[CheckItem]:
    items = [
        CheckItem("env.python", "env", _OK, sys.version.split()[0]),
        CheckItem("env.platform", "env", _OK,
                  f"{platform.system()} {platform.release()} ({platform.machine()})"),
        CheckItem("env.cwd", "env", _OK, os.getcwd()),
    ]
    for key in ("CLEVRER_ROOT", "LATENTDYNAMICS_ASSETS", "RAEV2_SRC",
                "DINOv2_HUB", "DINOv3_ROOT"):
        value = os.environ.get(key)
        items.append(CheckItem(
            f"env.{key}", "env", _OK if value else _SKIP,
            value if value else "not set (using config/default)"))
    return items


def _selection_items(config: RunConfig, catalog: Catalog) -> list[CheckItem]:
    items: list[CheckItem] = []
    if not config.selection:
        items.append(CheckItem("selection", "selection", _WARN,
                               "selection is empty; only self-check will run"))
        return items
    for token in config.selection:
        if token in catalog.experiments or token.startswith("stage:") \
                or token in ("*", "all") or any(ch in token for ch in "*?["):
            items.append(CheckItem(f"selection.{token}", "selection", _OK,
                                   token))
        else:
            items.append(CheckItem(f"selection.{token}", "selection", _ERROR,
                                   f"unknown experiment or selector: {token!r}"))
    return items


def run_self_check(config: RunConfig, catalog: Catalog, *,
                   required_asset_ids: Iterable[str] | None = None,
                   hash_assets: bool = False,
                   require_gpu: bool | None = None,
                   required_gpu_gb: float = 0.0,
                   min_free_gb: float | None = None,
                   touch_paths: bool = True) -> CheckReport:
    """Run the startup checks and return a structured report.

    ``required_asset_ids`` restricts hard failures to assets that the selected
    experiments actually need.  Missing assets outside the selection are
    reported as warnings.  If ``None``, every required catalog asset is hard.
    """
    report = CheckReport()
    required = None if required_asset_ids is None else set(required_asset_ids)
    if require_gpu is None:
        require_gpu = bool(config.options.get("require_gpu", False))
    if min_free_gb is None:
        min_free_gb = float(config.options.get("min_free_gb", 0.0))

    report.add(CheckItem("config", "config", _OK,
                         f"{config.config_path} (run {config.run_id})",
                         path=str(config.config_path),
                         details={"seeds": list(config.seeds()),
                                  "selection": list(config.selection)}))
    report.add(CheckItem("catalog", "catalog", _OK,
                         f"{len(catalog.assets)} assets, "
                         f"{len(catalog.artifacts)} artifacts, "
                         f"{len(catalog.experiments)} experiments",
                         path=str(catalog.path) if catalog.path else None))

    for item in _selection_items(config, catalog):
        report.add(item)
    for item in _check_paths(config, min_free_gb, touch=touch_paths):
        report.add(item)
    for item in _env_items(config):
        report.add(item)

    # External roots are informative; the concrete asset checks below decide
    # whether a missing root is fatal for the selected experiments.
    for key, value in config.external.items():
        path = Path(value)
        status = _OK if path.exists() else _WARN
        report.add(CheckItem(f"external.{key}", "external", status,
                             "exists" if path.exists() else "missing",
                             path=str(path)))

    for asset_id in sorted(catalog.assets):
        spec = catalog.assets[asset_id]
        try:
            path = (Path(config.expand(spec.path))
                    if spec.path and spec.kind not in ("python_package", "env")
                    else None)
        except (KeyError, ValueError) as error:
            report.add(CheckItem(asset_id, "asset", _ERROR,
                                 f"cannot expand path: {error}"))
            continue
        selected_required = required is None or asset_id in required
        hash_file = bool(hash_assets or spec.hash) and spec.kind in (
            "file", "json", "torch_checkpoint")
        item = _timed(asset_id, "asset",
                      lambda spec=spec, path=path, hash_file=hash_file:
                      _check_asset(spec, path, hash_file=hash_file),
                      path=str(path) if path else None)
        if item.status == _ERROR and not selected_required:
            item.message = f"{item.message} (not required by selection)"
            item.status = _WARN
        if item.status == _ERROR and not spec.required and selected_required:
            item.message = f"{item.message} (optional asset)"
            item.status = _WARN
        report.add(item)

    gpu_item, gpu_info = _check_gpu(required_gpu_gb, require_gpu=require_gpu)
    report.gpu = gpu_info
    report.add(gpu_item)

    report.add(CheckItem(
        "data.clevrer", "data", _OK if any(
            asset_id.startswith("clevrer.") for asset_id in catalog.assets)
        else _SKIP,
        "CLEVRER asset checks are catalog-driven"))
    report.finish()
    return report


__all__ = [
    "CheckItem",
    "CheckReport",
    "run_self_check",
]
