"""Run manifests and per-experiment records.

These are the only files the rest of the project should rely on.  They are
plain JSON with a ``schema_version`` so later tooling can read old runs.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .catalog import Catalog
from .checks import CheckReport
from .config import RunConfig
from .planner import Job, Plan
from .util import (
    canonical_json,
    now_iso,
    sha256_file,
    sha256_text,
    write_json,
    write_text,
)


def git_info(repo_root: Path) -> dict[str, Any] | None:
    if not (repo_root / ".git").exists():
        return None
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=8, check=False)
        branch = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=8, check=False)
        dirty = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=8, check=False)
        return {
            "root": str(repo_root),
            "commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        }
    except (OSError, subprocess.SubprocessError) as error:
        return {"root": str(repo_root), "error": str(error)}


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "packages": {
            name: _package_version(name)
            for name in ("torch", "numpy", "transformers", "Pillow",
                         "opencv-python", "scipy", "PyYAML")
        },
    }


def config_digest(config: RunConfig) -> str:
    return sha256_text(canonical_json(config.to_dict()))


def code_hashes(package_root: Path) -> dict[str, str]:
    """Hash the framework source files, which are often untracked early on."""
    hashes: dict[str, str] = {}
    main = package_root / "main.py"
    if main.is_file():
        hashes["main.py"] = sha256_file(main)
    for path in sorted((package_root / "ldclean").rglob("*.py")):
        hashes[f"ldclean/{path.relative_to(package_root / 'ldclean')}"] = sha256_file(path)
    return hashes


def plan_summary(plan: Plan) -> dict[str, Any]:
    return {
        "selection": list(plan.selection),
        "summary": plan.counts(),
        "required_asset_ids": sorted(plan.required_asset_ids),
        "required_gpu_gb": plan.required_gpu_gb,
        "jobs": [
            {
                "experiment": job.experiment,
                "key": job.key,
                "status": job.status,
                "order": job.order,
                "runner": job.runner,
                "missing": list(job.missing),
            }
            for job in plan.jobs
        ],
    }


def write_run_artifacts(run_dir: Path, config: RunConfig, catalog: Catalog,
                        checks: CheckReport, plan: Plan,
                        *, repo_root: Path,
                        code_root: Path | None = None) -> dict[str, Any]:
    """Write config, check, plan and manifest files; return the manifest."""
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.resolved.json", config.to_dict())
    if config.config_path.is_file():
        write_text(run_dir / "config.source.yaml",
                   config.config_path.read_text(encoding="utf-8"))
    write_json(run_dir / "checks.json", checks.to_dict())
    write_json(run_dir / "assets.lock.json", checks.asset_lock(catalog))
    write_json(run_dir / "plan.json", plan.to_dict())

    catalog_info: dict[str, Any] = {
        "path": str(catalog.path) if catalog.path else None,
        "assets": len(catalog.assets),
        "artifacts": len(catalog.artifacts),
        "experiments": len(catalog.experiments),
    }
    if catalog.path and catalog.path.is_file():
        catalog_info["sha256"] = sha256_file(catalog.path)

    code_root = code_root or Path(__file__).resolve().parents[1]
    manifest = {
        "schema_version": 1,
        "run_id": config.run_id,
        "created_at": now_iso(),
        "config": {
            "path": str(config.config_path),
            "sha256": config_digest(config),
        },
        "catalog": catalog_info,
        "code": {
            "version": __version__,
            "sha256": code_hashes(code_root),
        },
        "seeds": list(config.seeds()),
        "selection": list(config.selection),
        "checks": {
            "summary": checks.counts(),
            "ok": checks.ok(),
        },
        "plan": plan_summary(plan),
        "git": git_info(repo_root),
        "environment": environment_info(),
        "paths": config.paths.to_dict(),
        "external": dict(config.external),
    }
    write_json(run_dir / "manifest.json", manifest)
    return manifest


@dataclass
class ExperimentRecord:
    experiment: str
    job: str
    status: str
    seed: str | None = None
    selector: dict[str, str] = field(default_factory=dict)
    runner: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    command: list[str] | None = None
    outputs: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    traceback: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "experiment": self.experiment,
            "job": self.job,
            "seed": self.seed,
            "selector": dict(self.selector),
            "status": self.status,
            "runner": self.runner,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "command": self.command,
            "outputs": list(self.outputs),
            "metrics": self.metrics,
            "error": self.error,
            "traceback": self.traceback,
        }


def record_path(run_dir: Path, job: Job) -> Path:
    safe = job.key.replace("/", "_").replace("\\", "_")
    return run_dir / "experiments" / job.experiment / f"{safe}.json"


def write_experiment_record(run_dir: Path, record: ExperimentRecord) -> Path:
    safe = record.job.replace("/", "_").replace("\\", "_")
    path = run_dir / "experiments" / record.experiment / f"{safe}.json"
    write_json(path, record.to_dict())
    return path


def read_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


__all__ = [
    "ExperimentRecord",
    "config_digest",
    "environment_info",
    "git_info",
    "plan_summary",
    "read_manifest",
    "record_path",
    "write_experiment_record",
    "write_run_artifacts",
]
