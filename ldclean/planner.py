"""Expand selected experiments into jobs, resolve prerequisites and order them.

A job is one ``(experiment, dimension values)`` pair.  A prerequisite is
satisfied when the referenced artifact exists on disk (validated) or when a
selected producer job can create it earlier in the same run.  Selection does
not need to include the whole chain: any subset whose prerequisites already
exist is runnable.
"""

from __future__ import annotations

import fnmatch
import itertools
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .artifacts import ArtifactInstance, resolve_artifact, validate_artifact
from .catalog import ArtifactSpec, Catalog, ExperimentSpec, Requirement
from .checks import CheckReport
from .config import RunConfig
from .errors import PlanError
from .util import human_table

_STATUS_ORDER = {"blocked": 0, "configured": 1, "ready": 2, "done": 3}


@dataclass
class RequirementState:
    requirement: Requirement
    status: str
    message: str = ""
    asset_id: str | None = None
    artifact: ArtifactInstance | None = None
    producer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "kind": self.requirement.kind,
            "ref": self.requirement.ref,
            "status": self.status,
            "message": self.message,
        }
        if self.requirement.selector:
            payload["selector"] = dict(self.requirement.selector)
        if self.asset_id:
            payload["asset_id"] = self.asset_id
        if self.artifact is not None:
            payload["artifact"] = self.artifact.key
            payload["path"] = str(self.artifact.path)
        if self.producer:
            payload["producer"] = self.producer
        return payload


@dataclass
class Job:
    experiment: str
    selector: dict[str, str]
    key: str
    stage: int
    requirements: list[RequirementState] = field(default_factory=list)
    produces: list[ArtifactInstance] = field(default_factory=list)
    runner: str | None = None
    status: str = "blocked"
    missing: list[str] = field(default_factory=list)
    dependencies: set[str] = field(default_factory=set)
    order: int = 0

    @property
    def seed(self) -> str | None:
        return self.selector.get("seed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "key": self.key,
            "selector": dict(self.selector),
            "stage": self.stage,
            "status": self.status,
            "runner": self.runner,
            "dependencies": sorted(self.dependencies),
            "missing": list(self.missing),
            "requirements": [item.to_dict() for item in self.requirements],
            "produces": [
                {"artifact": item.key, "path": str(item.path)}
                for item in self.produces
            ],
            "order": self.order,
        }


@dataclass
class Plan:
    jobs: list[Job]
    selection: list[str]
    required_asset_ids: set[str] = field(default_factory=set)
    required_gpu_gb: float = 0.0

    def by_key(self) -> dict[str, Job]:
        return {job.key: job for job in self.jobs}

    def counts(self) -> dict[str, int]:
        counts = {key: 0 for key in _STATUS_ORDER}
        for job in self.jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
        return counts

    def executable(self) -> list[Job]:
        return [job for job in self.jobs if job.status == "ready"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "selection": list(self.selection),
            "summary": self.counts(),
            "required_asset_ids": sorted(self.required_asset_ids),
            "required_gpu_gb": self.required_gpu_gb,
            "jobs": [job.to_dict() for job in self.jobs],
        }

    def render(self, *, verbose: bool = False) -> str:
        rows = []
        for job in self.jobs:
            missing = "; ".join(job.missing)
            if not verbose and len(missing) > 72:
                missing = missing[:69] + "..."
            rows.append([
                job.order,
                job.experiment,
                job.key,
                job.status,
                "yes" if job.runner else "todo",
                missing,
            ])
        table = human_table(
            ["#", "experiment", "job", "status", "runner", "missing"], rows)
        counts = self.counts()
        summary = (f"plan: {counts.get('done', 0)} done, "
                   f"{counts.get('ready', 0)} ready, "
                   f"{counts.get('configured', 0)} configured, "
                   f"{counts.get('blocked', 0)} blocked")
        return f"{table}\n{summary}"


def select_experiments(selection: Iterable[str], catalog: Catalog) -> list[str]:
    """Expand selection tokens (id, glob, stage:N, tag:X, all/*)."""
    tokens = [token for token in selection if token]
    if not tokens:
        return []
    chosen: set[str] = set()
    for token in tokens:
        matched: set[str] = set()
        if token in ("all", "*"):
            matched = {key for key, spec in catalog.experiments.items()
                       if spec.enabled}
        elif token.startswith("stage:"):
            try:
                stage = int(token.split(":", 1)[1])
            except ValueError as error:
                raise PlanError(f"invalid stage selector {token!r}") from error
            matched = {key for key, spec in catalog.experiments.items()
                       if spec.stage == stage and spec.enabled}
        elif token.startswith("tag:"):
            tag = token.split(":", 1)[1]
            matched = {key for key, spec in catalog.experiments.items()
                       if tag in spec.tags and spec.enabled}
        elif any(ch in token for ch in "*?["):
            matched = {key for key, spec in catalog.experiments.items()
                       if fnmatch.fnmatch(key, token) and spec.enabled}
        elif token in catalog.experiments:
            matched = {token}
        if not matched:
            raise PlanError(f"selection token {token!r} matched no experiment")
        chosen.update(matched)
    order = {key: index for index, key in enumerate(catalog.experiment_order())}
    return sorted(chosen, key=lambda key: order.get(key, 10 ** 9))


def _dimension_values(spec: ExperimentSpec, config: RunConfig,
                      selectors: Mapping[str, tuple[str, ...]]) -> dict[str, list[str]]:
    dimensions: dict[str, list[str]] = {}
    for dim, values in spec.dimensions.items():
        if values == "$seeds":
            values_list = [str(seed) for seed in config.seeds()]
        elif isinstance(values, tuple):
            values_list = list(values)
        else:
            raise PlanError(
                f"{spec.id}: unsupported dimension value for {dim!r}")
        if dim in selectors:
            requested = list(selectors[dim])
            unknown = sorted(set(requested) - set(values_list))
            if unknown:
                raise PlanError(
                    f"{spec.id}: selector {dim}={unknown} not in "
                    f"{values_list}")
            values_list = requested
        dimensions[dim] = values_list
    unknown_dims = sorted(set(selectors) - set(spec.dimensions))
    if unknown_dims:
        raise PlanError(
            f"{spec.id}: selectors for unknown dimensions {unknown_dims}")
    return dimensions


def _job_key(experiment: str, selector: Mapping[str, str]) -> str:
    parts = ",".join(f"{key}={selector[key]}" for key in sorted(selector))
    return f"{experiment}[{parts}]" if parts else experiment


def _resolve_artifact_selector(requirement: Requirement, job_selector: Mapping[str, str],
                               spec: ArtifactSpec, job_key: str) -> dict[str, str]:
    if requirement.match == "same":
        source = {dim: job_selector[dim] for dim in spec.dimensions
                  if dim in job_selector}
    else:
        source = {}
        for dim in spec.dimensions:
            if dim in requirement.selector:
                value = requirement.selector[dim]
                if value.startswith("$"):
                    target = value[1:]
                    if target not in job_selector:
                        raise PlanError(
                            f"{job_key}: selector {dim}={value!r} refers to "
                            f"unknown job dimension {target!r}")
                    value = job_selector[target]
                source[dim] = value
            elif dim in job_selector:
                source[dim] = job_selector[dim]
    missing = [dim for dim in spec.dimensions if dim not in source]
    if missing:
        raise PlanError(
            f"{job_key}: cannot resolve artifact {spec.id!r} dimensions "
            f"{missing}; add a selector or a matching job dimension")
    return source


def expand_jobs(config: RunConfig, catalog: Catalog) -> list[Job]:
    """Expand the selection into jobs without touching the filesystem."""
    selected = select_experiments(config.selection, catalog)
    jobs: list[Job] = []
    for experiment_id in selected:
        spec = catalog.experiments[experiment_id]
        if not spec.enabled:
            raise PlanError(f"experiment {experiment_id!r} is disabled")
        selectors = config.selectors.get(experiment_id, {})
        dimensions = _dimension_values(spec, config, selectors)
        names = sorted(dimensions)
        combos = itertools.product(*(dimensions[name] for name in names)) \
            if names else [()]
        for combo in combos:
            selector = dict(zip(names, combo))
            key = _job_key(experiment_id, selector)
            requirements = spec.requirements_for(selector)
            states: list[RequirementState] = []
            for requirement in requirements:
                try:
                    ref = config.expand(requirement.ref, selector) \
                        if "{" in requirement.ref else requirement.ref
                except (KeyError, ValueError) as error:
                    raise PlanError(
                        f"{key}: cannot expand requirement "
                        f"{requirement.ref!r}: {error}") from error
                if requirement.kind == "artifact":
                    if ref not in catalog.artifacts:
                        raise PlanError(
                            f"{key}: unknown artifact {ref!r}")
                elif requirement.kind == "asset" and "{" not in requirement.ref \
                        and ref not in catalog.assets:
                    raise PlanError(f"{key}: unknown asset {ref!r}")
                states.append(RequirementState(requirement=requirement,
                                               status="unchecked",
                                               asset_id=ref))
            produces: list[ArtifactInstance] = []
            for artifact_id in spec.produces:
                artifact_spec = catalog.artifacts[artifact_id]
                missing = [dim for dim in artifact_spec.dimensions
                           if dim not in selector]
                if missing:
                    raise PlanError(
                        f"{key}: produced artifact {artifact_id!r} needs "
                        f"dimensions {missing}")
                produces.append(resolve_artifact(artifact_spec, selector, config))
            jobs.append(Job(experiment=experiment_id, selector=selector, key=key,
                            stage=spec.stage, requirements=states,
                            produces=produces, runner=spec.runner))
    return jobs


def collect_requirements(jobs: Iterable[Job]) -> tuple[set[str], float]:
    asset_ids: set[str] = set()
    gpu_gb = 0.0
    for job in jobs:
        for state in job.requirements:
            requirement = state.requirement
            if requirement.kind in ("asset", "package"):
                asset_ids.add(state.asset_id or requirement.ref)
            elif requirement.kind == "gpu":
                try:
                    gpu_gb = max(gpu_gb, float(requirement.ref))
                except ValueError:
                    pass
    return asset_ids, gpu_gb


def _check_status(check_map: Mapping[str, Any], asset_id: str) -> tuple[bool, str]:
    item = check_map.get(asset_id)
    if item is None:
        return False, f"asset {asset_id!r} was not checked"
    if item.status in ("ok", "warn"):
        return True, item.message
    return False, item.message


def _producer_job(catalog: Catalog, jobs_by_key: Mapping[str, Job],
                  jobs_by_experiment: Mapping[str, list[Job]],
                  artifact_id: str, selector: Mapping[str, str]) -> Job | None:
    producer = catalog.producer_of(artifact_id)
    if producer is None:
        return None
    for job in jobs_by_experiment.get(producer, ()):
        if all(job.selector.get(dim) == value
               for dim, value in selector.items()):
            return job
    return None


def _find_producer_key(catalog: Catalog, artifact_id: str) -> str | None:
    return catalog.producer_of(artifact_id)


def _topological(jobs: list[Job]) -> list[Job]:
    by_key = {job.key: job for job in jobs}
    state: dict[str, int] = {}
    ordered: list[Job] = []
    stack: list[str] = []

    def visit(key: str) -> None:
        mark = state.get(key, 0)
        if mark == 1:
            raise PlanError(
                f"job dependency cycle: {' -> '.join(stack + [key])}")
        if mark == 2:
            return
        state[key] = 1
        stack.append(key)
        for dependency in sorted(by_key[key].dependencies):
            if dependency in by_key:
                visit(dependency)
        stack.pop()
        state[key] = 2
        ordered.append(by_key[key])

    for job in sorted(jobs, key=lambda item: (item.stage, item.experiment,
                                              item.key)):
        visit(job.key)
    return ordered


def build_plan(jobs: list[Job], config: RunConfig, catalog: Catalog,
               checks: CheckReport) -> Plan:
    """Resolve artifact/asset prerequisites and compute job statuses."""
    check_map = checks.by_id()
    jobs_by_experiment: dict[str, list[Job]] = {}
    for job in jobs:
        jobs_by_experiment.setdefault(job.experiment, []).append(job)
    jobs_by_key = {job.key: job for job in jobs}

    # First pass: artifact dependencies and producer links.
    for job in jobs:
        for state in job.requirements:
            requirement = state.requirement
            if requirement.kind in ("asset", "package"):
                asset_id = state.asset_id or requirement.ref
                ok, message = _check_status(check_map, asset_id)
                state.status = "ok" if ok else "missing"
                state.message = message if ok else f"{asset_id}: {message}"
                continue
            if requirement.kind == "gpu":
                try:
                    need = float(requirement.ref)
                except ValueError:
                    state.status = "missing"
                    state.message = f"invalid GPU requirement {requirement.ref!r}"
                    continue
                gpu = checks.gpu or {}
                devices = gpu.get("devices") or []
                best = max((device.get("free_gb", 0.0) for device in devices),
                           default=0.0)
                if devices and best >= need:
                    state.status = "ok"
                    state.message = f"{best:.1f} GiB free >= {need:.1f} GiB"
                else:
                    state.status = "missing"
                    state.message = (f"GPU with {need:.1f} GiB free "
                                     f"not available (best {best:.1f})")
                continue
            if requirement.kind == "env":
                value = os.environ.get(requirement.ref)
                state.status = "ok" if value else "missing"
                state.message = ("set" if value else
                                 f"environment variable {requirement.ref!r} "
                                 f"is not set")
                continue
            if requirement.kind == "artifact":
                spec = catalog.artifacts.get(requirement.ref)
                if spec is None:
                    state.status = "missing"
                    state.message = f"unknown artifact {requirement.ref!r}"
                    continue
                try:
                    selector = _resolve_artifact_selector(
                        requirement, job.selector, spec, job.key)
                except PlanError as error:
                    state.status = "missing"
                    state.message = str(error)
                    continue
                instance = resolve_artifact(spec, selector, config)
                validation = validate_artifact(instance)
                state.artifact = instance
                if validation.ok:
                    state.status = "ok"
                    state.message = "exists"
                    continue
                producer = _producer_job(catalog, jobs_by_key,
                                         jobs_by_experiment, spec.id, selector)
                if producer is None:
                    producer_id = _find_producer_key(catalog, spec.id)
                    state.status = "missing"
                    state.message = (
                        f"artifact missing and producer "
                        f"{producer_id or 'unknown'!r} is not selected")
                    continue
                if producer.key == job.key:
                    state.status = "missing"
                    state.message = "own artifact missing (resume is not enabled)"
                    continue
                job.dependencies.add(producer.key)
                state.status = "pending"
                state.message = f"waiting for {producer.key}"
                state.producer = producer.key
                continue
            state.status = "missing"
            state.message = f"unknown requirement kind {requirement.kind!r}"

    ordered = _topological(jobs)
    for index, job in enumerate(ordered):
        job.order = index + 1
        produced_ok = all(validate_artifact(item).ok for item in job.produces)
        if produced_ok:
            job.status = "done"
            continue
        missing = [state.message for state in job.requirements
                   if state.status == "missing"]
        if missing:
            job.status = "blocked"
            job.missing = missing
            continue
        blocked_dependency = None
        for dependency in sorted(job.dependencies):
            producer = jobs_by_key.get(dependency)
            if producer is None:
                blocked_dependency = f"missing dependency job {dependency}"
                break
            if producer.status in ("blocked", "configured"):
                blocked_dependency = (
                    f"dependency {producer.key} is {producer.status}")
                break
        if blocked_dependency:
            job.status = "blocked"
            job.missing = [blocked_dependency]
            continue
        job.status = "ready" if job.runner else "configured"
        job.missing = []

    required_assets, required_gpu = collect_requirements(ordered)
    return Plan(jobs=ordered, selection=list(config.selection),
                required_asset_ids=required_assets,
                required_gpu_gb=required_gpu)


def catalog_rows(catalog: Catalog) -> list[list[str]]:
    rows: list[list[str]] = []
    for experiment_id in catalog.experiment_order():
        spec = catalog.experiments[experiment_id]

        def render(value: Any) -> str:
            if value == "$seeds":
                return "$seeds"
            if isinstance(value, tuple):
                return "|".join(value)
            return str(value)

        dims = ", ".join(
            f"{dim}={render(value)}"
            for dim, value in spec.dimensions.items()) or "-"
        requirements = len(spec.requires) + sum(
            len(items) for by_value in spec.requires_by.values()
            for items in by_value.values())
        rows.append([
            experiment_id,
            str(spec.stage),
            dims,
            str(requirements),
            ", ".join(spec.produces) or "-",
            spec.runner or "todo",
        ])
    return rows


def render_catalog(catalog: Catalog) -> str:
    table = human_table(
        ["experiment", "stage", "dimensions", "reqs", "produces", "runner"],
        catalog_rows(catalog))
    return f"{table}\n{len(catalog.experiments)} experiments, "\
           f"{len(catalog.assets)} assets, {len(catalog.artifacts)} artifacts"


__all__ = [
    "Job",
    "Plan",
    "RequirementState",
    "build_plan",
    "collect_requirements",
    "expand_jobs",
    "render_catalog",
    "select_experiments",
]
