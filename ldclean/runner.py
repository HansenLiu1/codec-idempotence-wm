"""Execution framework.

A catalog entry becomes executable as soon as its ``runner`` points at a
callable ``module:function``; the framework imports it, runs it, validates
that the declared artifacts appeared, and writes a per-job record.
"""

from __future__ import annotations

import importlib
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .artifacts import validate_artifact
from .catalog import Catalog
from .checks import CheckReport
from .config import RunConfig
from .manifest import ExperimentRecord, record_path
from .planner import Job, Plan
from .util import now_iso, write_json


@dataclass
class RunnerContext:
    job: Job
    config: RunConfig
    catalog: Catalog
    checks: CheckReport
    run_dir: Path
    log_path: Path

    @property
    def seed(self) -> str | None:
        return self.job.selector.get("seed")

    @property
    def selector(self) -> dict[str, str]:
        return dict(self.job.selector)

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.config.experiment_params.get(self.job.experiment, {}))

    def asset_path(self, asset_id: str) -> Path | None:
        item = self.checks.by_id().get(asset_id)
        if item is None or not item.path:
            return None
        return Path(item.path)


@dataclass
class ExecutionReport:
    records: list[ExperimentRecord] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.records:
            counts[record.status] = counts.get(record.status, 0) + 1
        return counts

    def ok(self) -> bool:
        return all(record.status in ("completed", "skipped") for record in self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "summary": self.counts(),
            "records": [record.to_dict() for record in self.records],
        }


def _load_runner(spec: str) -> Callable[[RunnerContext], Mapping[str, Any] | None]:
    if ":" not in spec:
        raise ValueError(f"runner must be 'module:function', got {spec!r}")
    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if function is None or not callable(function):
        raise AttributeError(f"{module_name}.{function_name} is not callable")
    return function


def _write_record(run_dir: Path, record: ExperimentRecord) -> None:
    path = record_path(run_dir, Job(
        experiment=record.experiment,
        selector=record.selector,
        key=record.job,
        stage=0,
    ))
    write_json(path, record.to_dict())


def execute_plan(plan: Plan, config: RunConfig, catalog: Catalog,
                 checks: CheckReport, *, stop_on_error: bool = True,
                 force: bool = False) -> ExecutionReport:
    report = ExecutionReport()
    for job in plan.jobs:
        if job.status == "done" and not force:
            record = ExperimentRecord(
                experiment=job.experiment, job=job.key, seed=job.seed,
                selector=dict(job.selector), status="skipped",
                runner=job.runner, started_at=now_iso(), finished_at=now_iso(),
                duration_s=0.0, metrics={"reason": "artifacts already exist"})
            _write_record(config.run_dir, record)
            report.records.append(record)
            continue
        if job.status == "blocked":
            record = ExperimentRecord(
                experiment=job.experiment, job=job.key, seed=job.seed,
                selector=dict(job.selector), status="blocked",
                runner=job.runner, started_at=now_iso(), finished_at=now_iso(),
                duration_s=0.0, error="; ".join(job.missing))
            _write_record(config.run_dir, record)
            report.records.append(record)
            continue
        if job.runner is None:
            record = ExperimentRecord(
                experiment=job.experiment, job=job.key, seed=job.seed,
                selector=dict(job.selector), status="unimplemented",
                runner=None, started_at=now_iso(), finished_at=now_iso(),
                duration_s=0.0,
                error="catalog entry has no runner; framework-only pass")
            _write_record(config.run_dir, record)
            report.records.append(record)
            continue

        log_path = config.run_dir / "logs" / f"{job.key}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started_at = now_iso()
        started = time.perf_counter()
        error: str | None = None
        trace: str | None = None
        metrics: dict[str, Any] = {}
        try:
            runner = _load_runner(job.runner)
            result = runner(RunnerContext(
                job=job, config=config, catalog=catalog, checks=checks,
                run_dir=config.run_dir, log_path=log_path))
            if isinstance(result, Mapping):
                metrics = dict(result)
        except Exception as caught:  # noqa: BLE001 - record and optionally stop
            error = f"{type(caught).__name__}: {caught}"
            trace = traceback.format_exc()
        finished_at = now_iso()
        duration = time.perf_counter() - started
        outputs = [str(item.path) for item in job.produces]
        produced_ok = all(validate_artifact(item).ok for item in job.produces)
        if error is None and not produced_ok:
            error = "declared artifacts are missing or invalid after the run"
        status = "completed" if error is None else "failed"
        record = ExperimentRecord(
            experiment=job.experiment, job=job.key, seed=job.seed,
            selector=dict(job.selector), status=status, runner=job.runner,
            started_at=started_at, finished_at=finished_at,
            duration_s=round(duration, 3), outputs=outputs, metrics=metrics,
            error=error, traceback=trace)
        _write_record(config.run_dir, record)
        report.records.append(record)
        if error is not None and stop_on_error:
            break
    write_json(config.run_dir / "execution.json", report.to_dict())
    return report


__all__ = [
    "ExecutionReport",
    "RunnerContext",
    "execute_plan",
]
