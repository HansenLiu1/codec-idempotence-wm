"""Static catalog: external assets, produced artifacts and experiment specs.

Everything that describes *what an experiment needs* lives here, not in the
runner.  The run file only selects experiments and seeds.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import CatalogError
from .util import template_fields

SCHEMA_VERSION = 1

_TOP_KEYS = {"schema_version", "assets", "artifacts", "experiments"}
_ASSET_KEYS = {"kind", "path", "required", "description", "children",
               "min_bytes", "min_items", "min_bytes_total", "sample",
               "expect", "required_keys", "module", "distribution",
               "min_version", "sha256", "hash", "allow_empty", "recursive"}
_ARTIFACT_KEYS = {"path", "kind", "dimensions", "min_bytes", "required_keys",
                  "expect", "description", "validator"}
_EXPERIMENT_KEYS = {"stage", "description", "dimensions", "requires",
                    "requires_by", "produces", "runner", "enabled", "tags",
                    "notes"}
_REQUIREMENT_KEYS = {"asset", "artifact", "package", "gpu_memory_gb", "env",
                     "selector", "match", "min_version", "description"}

_ASSET_KINDS = {"dir", "file", "file_glob", "json_glob", "json",
                "torch_checkpoint", "python_package", "env", "git_repo"}
_ARTIFACT_KINDS = {"file", "json", "torch_checkpoint", "dir"}
_TEMPLATE_MATCH = re.compile(r"\{[^}]+\}")

_PRODUCER_EDGE: dict[str, str] = {}


@dataclass(frozen=True)
class AssetSpec:
    id: str
    kind: str
    path: str | None = None
    required: bool = True
    description: str = ""
    children: tuple[str, ...] = ()
    min_bytes: int = 0
    min_items: int = 0
    min_bytes_total: int = 0
    sample: int = 0
    expect: str | None = None
    required_keys: tuple[str, ...] = ()
    module: str | None = None
    distribution: str | None = None
    min_version: str | None = None
    sha256: str | None = None
    hash: bool = False
    allow_empty: bool = False
    recursive: bool = True


@dataclass(frozen=True)
class ArtifactSpec:
    id: str
    path: str
    kind: str
    dimensions: tuple[str, ...]
    min_bytes: int = 1
    required_keys: tuple[str, ...] = ()
    expect: str | None = None
    description: str = ""


@dataclass(frozen=True)
class Requirement:
    kind: str
    ref: str
    selector: dict[str, str] = field(default_factory=dict)
    match: str | None = None
    min_version: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind, "ref": self.ref}
        if self.selector:
            payload["selector"] = dict(self.selector)
        if self.match:
            payload["match"] = self.match
        if self.min_version:
            payload["min_version"] = self.min_version
        if self.description:
            payload["description"] = self.description
        return payload


@dataclass(frozen=True)
class ExperimentSpec:
    id: str
    stage: int
    description: str
    dimensions: dict[str, tuple[str, ...] | str]
    requires: tuple[Requirement, ...]
    requires_by: dict[str, dict[str, tuple[Requirement, ...]]]
    produces: tuple[str, ...]
    runner: str | None
    enabled: bool = True
    tags: tuple[str, ...] = ()
    notes: str = ""

    def requirements_for(self, selector: Mapping[str, str]) -> list[Requirement]:
        result = list(self.requires)
        for dim, by_value in self.requires_by.items():
            value = selector.get(dim)
            if value is not None and value in by_value:
                result.extend(by_value[value])
        return result


@dataclass(frozen=True)
class Catalog:
    schema_version: int
    assets: dict[str, AssetSpec]
    artifacts: dict[str, ArtifactSpec]
    experiments: dict[str, ExperimentSpec]
    path: Path | None = None

    # -- lookup ---------------------------------------------------------
    def producer_of(self, artifact_id: str) -> str | None:
        for experiment in self.experiments.values():
            if artifact_id in experiment.produces:
                return experiment.id
        return None

    def matching_assets(self, ref: str) -> list[str]:
        if "{" not in ref:
            return [ref] if ref in self.assets else []
        pattern = _TEMPLATE_MATCH.sub("*", ref)
        return sorted(fnmatch.filter(self.assets, pattern))

    def matching_artifacts(self, ref: str) -> list[str]:
        if "{" not in ref:
            return [ref] if ref in self.artifacts else []
        pattern = _TEMPLATE_MATCH.sub("*", ref)
        return sorted(fnmatch.filter(self.artifacts, pattern))

    def experiment_order(self) -> list[str]:
        return sorted(self.experiments,
                      key=lambda key: (self.experiments[key].stage, key))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "assets": {key: vars(value) for key, value in self.assets.items()},
            "artifacts": {key: vars(value)
                          for key, value in self.artifacts.items()},
            "experiments": {
                key: {
                    "stage": value.stage,
                    "description": value.description,
                    "dimensions": {k: list(v) if isinstance(v, list) else v
                                   for k, v in value.dimensions.items()},
                    "requires": [req.to_dict() for req in value.requires],
                    "requires_by": {
                        dim: {val: [req.to_dict() for req in reqs]
                              for val, reqs in by_value.items()}
                        for dim, by_value in value.requires_by.items()},
                    "produces": list(value.produces),
                    "runner": value.runner,
                    "enabled": value.enabled,
                    "tags": list(value.tags),
                    "notes": value.notes,
                }
                for key, value in self.experiments.items()
            },
        }


def _check_keys(mapping: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise CatalogError(f"unknown key(s) in {where}: {', '.join(unknown)}")


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CatalogError(f"{where} must be a mapping")
    return value


def _string(value: Any, where: str, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not value:
        raise CatalogError(f"{where} must be a non-empty string")
    return value


def _int(value: Any, where: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CatalogError(f"{where} must be an integer >= {minimum}")
    return value


def _list_of_strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise CatalogError(f"{where} must be a list of strings")
    return tuple(value)


def _parse_asset(asset_id: str, raw: Any) -> AssetSpec:
    mapping = _mapping(raw, f"assets.{asset_id}")
    _check_keys(mapping, _ASSET_KEYS, f"assets.{asset_id}")
    kind = _string(mapping.get("kind"), f"assets.{asset_id}.kind")
    if kind not in _ASSET_KINDS:
        raise CatalogError(
            f"assets.{asset_id}.kind {kind!r} is not one of "
            f"{sorted(_ASSET_KINDS)}")
    path = mapping.get("path")
    if kind not in ("python_package", "env") or path is not None:
        path = _string(path, f"assets.{asset_id}.path")
    expect = mapping.get("expect")
    if expect is not None and expect not in ("dict", "list"):
        raise CatalogError(f"assets.{asset_id}.expect must be 'dict' or 'list'")
    return AssetSpec(
        id=asset_id,
        kind=kind,
        path=path,
        required=bool(mapping.get("required", True)),
        description=str(mapping.get("description", "")),
        children=_list_of_strings(mapping.get("children"),
                                  f"assets.{asset_id}.children"),
        min_bytes=_int(mapping.get("min_bytes", 0),
                       f"assets.{asset_id}.min_bytes"),
        min_items=_int(mapping.get("min_items", 0),
                       f"assets.{asset_id}.min_items"),
        min_bytes_total=_int(mapping.get("min_bytes_total", 0),
                             f"assets.{asset_id}.min_bytes_total"),
        sample=_int(mapping.get("sample", 0),
                    f"assets.{asset_id}.sample"),
        expect=expect,
        required_keys=_list_of_strings(
            mapping.get("required_keys"),
            f"assets.{asset_id}.required_keys"),
        module=_string(mapping.get("module"),
                       f"assets.{asset_id}.module", allow_none=True),
        distribution=_string(mapping.get("distribution"),
                             f"assets.{asset_id}.distribution",
                             allow_none=True),
        min_version=_string(mapping.get("min_version"),
                            f"assets.{asset_id}.min_version",
                            allow_none=True),
        sha256=_string(mapping.get("sha256"),
                       f"assets.{asset_id}.sha256", allow_none=True),
        hash=bool(mapping.get("hash", False)),
        allow_empty=bool(mapping.get("allow_empty", False)),
        recursive=bool(mapping.get("recursive", True)),
    )


def _parse_artifact(artifact_id: str, raw: Any,
                    experiment_dims: dict[str, set[str]]) -> ArtifactSpec:
    mapping = _mapping(raw, f"artifacts.{artifact_id}")
    _check_keys(mapping, _ARTIFACT_KEYS, f"artifacts.{artifact_id}")
    kind = _string(mapping.get("kind"), f"artifacts.{artifact_id}.kind")
    if kind not in _ARTIFACT_KINDS:
        raise CatalogError(
            f"artifacts.{artifact_id}.kind {kind!r} is not one of "
            f"{sorted(_ARTIFACT_KINDS)}")
    dimensions = _list_of_strings(
        mapping.get("dimensions"), f"artifacts.{artifact_id}.dimensions")
    if len(set(dimensions)) != len(dimensions):
        raise CatalogError(
            f"artifacts.{artifact_id}.dimensions contains duplicates")
    path = _string(mapping.get("path"), f"artifacts.{artifact_id}.path")
    allowed = set(dimensions) | {"runs", "run_dir", "reports", "cache",
                                 "logs", "artifacts", "base_dir"}
    fields = set(template_fields(path))
    unknown = fields - allowed
    if unknown:
        raise CatalogError(
            f"artifacts.{artifact_id}.path uses unknown fields "
            f"{sorted(unknown)}; allowed {sorted(allowed)}")
    expect = mapping.get("expect")
    if expect is not None and expect not in ("dict", "list"):
        raise CatalogError(
            f"artifacts.{artifact_id}.expect must be 'dict' or 'list'")
    return ArtifactSpec(
        id=artifact_id,
        path=path,
        kind=kind,
        dimensions=dimensions,
        min_bytes=_int(mapping.get("min_bytes", 1 if kind != "dir" else 0),
                       f"artifacts.{artifact_id}.min_bytes"),
        required_keys=_list_of_strings(
            mapping.get("required_keys"),
            f"artifacts.{artifact_id}.required_keys"),
        expect=expect,
        description=str(mapping.get("description", "")),
    )


def _parse_requirement(raw: Any, where: str) -> Requirement:
    mapping = _mapping(raw, where)
    _check_keys(mapping, _REQUIREMENT_KEYS, where)
    primary = [key for key in ("asset", "artifact", "package",
                               "gpu_memory_gb", "env") if key in mapping]
    if len(primary) != 1:
        raise CatalogError(
            f"{where} must contain exactly one of "
            f"{['asset', 'artifact', 'package', 'gpu_memory_gb', 'env']}")
    key = primary[0]
    kind = "gpu" if key == "gpu_memory_gb" else key
    ref_raw = mapping[key]
    if key == "gpu_memory_gb":
        ref = str(_int(ref_raw, f"{where}.gpu_memory_gb", minimum=0))
    else:
        ref = _string(ref_raw, f"{where}.{key}")
    selector_raw = mapping.get("selector") or {}
    selector = _mapping(selector_raw, f"{where}.selector")
    selector = {str(k): str(v) for k, v in selector.items()}
    match = mapping.get("match")
    if match is not None and match != "same":
        raise CatalogError(f"{where}.match must be 'same' when set")
    return Requirement(
        kind=kind,
        ref=ref,
        selector=selector,
        match=match,
        min_version=_string(mapping.get("min_version"),
                            f"{where}.min_version", allow_none=True),
        description=str(mapping.get("description", "")),
    )


def _validate_requirement_dims(requirement: Requirement, experiment_dims: set[str],
                               where: str) -> None:
    if requirement.kind == "asset":
        fields = set(template_fields(requirement.ref))
        unknown = fields - experiment_dims
        if unknown:
            raise CatalogError(
                f"{where}: asset reference {requirement.ref!r} uses "
                f"dimensions {sorted(unknown)} not declared by the experiment")
    if requirement.kind == "artifact":
        if requirement.match == "same":
            return
        for dim, value in requirement.selector.items():
            if value.startswith("$"):
                target = value[1:]
                if target not in experiment_dims:
                    raise CatalogError(
                        f"{where}: selector {dim}={value!r} refers to "
                        f"unknown dimension {target!r}")


def _parse_experiment(experiment_id: str, raw: Any,
                      assets: Mapping[str, AssetSpec],
                      artifacts: Mapping[str, ArtifactSpec]) -> ExperimentSpec:
    mapping = _mapping(raw, f"experiments.{experiment_id}")
    _check_keys(mapping, _EXPERIMENT_KEYS, f"experiments.{experiment_id}")
    dimensions_raw = _mapping(mapping.get("dimensions") or {},
                              f"experiments.{experiment_id}.dimensions")
    dimensions: dict[str, tuple[str, ...] | str] = {}
    for dim, values in dimensions_raw.items():
        if not isinstance(dim, str) or not dim:
            raise CatalogError(
                f"experiments.{experiment_id}.dimensions keys must be strings")
        if values == "$seeds":
            dimensions[dim] = "$seeds"
            continue
        if not isinstance(values, list) or not values:
            raise CatalogError(
                f"experiments.{experiment_id}.dimensions.{dim} must be a "
                f"non-empty list or '$seeds'")
        parsed = []
        for value in values:
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                parsed.append(str(value))
            else:
                raise CatalogError(
                    f"experiments.{experiment_id}.dimensions.{dim} values "
                    f"must be strings or integers")
        if len(set(parsed)) != len(parsed):
            raise CatalogError(
                f"experiments.{experiment_id}.dimensions.{dim} has duplicates")
        dimensions[dim] = tuple(parsed)
    if "$seeds" in dimensions and "seed" not in dimensions:
        raise CatalogError(
            f"experiments.{experiment_id}: '$seeds' is only valid for the "
            f"'seed' dimension")
    if "seed" in dimensions and dimensions["seed"] != "$seeds":
        raise CatalogError(
            f"experiments.{experiment_id}.dimensions.seed must be '$seeds'")

    common = tuple(_parse_requirement(item, f"experiments.{experiment_id}.requires[]")
                   for item in (mapping.get("requires") or []))
    requires_by_raw = _mapping(mapping.get("requires_by") or {},
                               f"experiments.{experiment_id}.requires_by")
    requires_by: dict[str, dict[str, tuple[Requirement, ...]]] = {}
    for dim, by_value in requires_by_raw.items():
        if dim not in dimensions:
            raise CatalogError(
                f"experiments.{experiment_id}.requires_by.{dim} is not a "
                f"declared dimension")
        by_map = _mapping(by_value, f"experiments.{experiment_id}.requires_by.{dim}")
        parsed_by: dict[str, tuple[Requirement, ...]] = {}
        for value, items in by_map.items():
            if not isinstance(items, list):
                raise CatalogError(
                    f"experiments.{experiment_id}.requires_by.{dim}.{value} "
                    f"must be a list")
            parsed_by[str(value)] = tuple(
                _parse_requirement(item,
                                   f"experiments.{experiment_id}.requires_by."
                                   f"{dim}.{value}[]")
                for item in items)
        requires_by[dim] = parsed_by

    produces = _list_of_strings(mapping.get("produces"),
                                f"experiments.{experiment_id}.produces")
    for artifact_id in produces:
        if artifact_id not in artifacts:
            raise CatalogError(
                f"experiments.{experiment_id} produces unknown artifact "
                f"{artifact_id!r}")
        spec = artifacts[artifact_id]
        unknown_dims = set(spec.dimensions) - set(dimensions)
        if unknown_dims:
            raise CatalogError(
                f"experiments.{experiment_id} produces {artifact_id!r} with "
                f"dimensions {sorted(unknown_dims)} not declared by the "
                f"experiment")
    runner = mapping.get("runner")
    if runner is not None:
        runner = _string(runner, f"experiments.{experiment_id}.runner")
        if ":" not in runner:
            raise CatalogError(
                f"experiments.{experiment_id}.runner must be 'module:function'")
    experiment_dims = set(dimensions)
    for requirement in common:
        _validate_requirement_dims(
            requirement, experiment_dims, f"experiments.{experiment_id}.requires")
        if requirement.kind == "asset" and "{" not in requirement.ref \
                and requirement.ref not in assets:
            raise CatalogError(
                f"experiments.{experiment_id} requires unknown asset "
                f"{requirement.ref!r}")
    for dim, by_value in requires_by.items():
        allowed_values = dimensions[dim]
        if isinstance(allowed_values, tuple):
            unknown_values = set(by_value) - set(allowed_values)
            if unknown_values:
                raise CatalogError(
                    f"experiments.{experiment_id}.requires_by.{dim} has "
                    f"values outside the dimension: {sorted(unknown_values)}")
        for value, items in by_value.items():
            for requirement in items:
                _validate_requirement_dims(
                    requirement, experiment_dims,
                    f"experiments.{experiment_id}.requires_by.{dim}.{value}")
                if requirement.kind == "asset" and "{" not in requirement.ref \
                        and requirement.ref not in assets:
                    raise CatalogError(
                        f"experiments.{experiment_id} requires unknown asset "
                        f"{requirement.ref!r}")
    return ExperimentSpec(
        id=experiment_id,
        stage=_int(mapping.get("stage", 0),
                   f"experiments.{experiment_id}.stage"),
        description=str(mapping.get("description", "")),
        dimensions=dimensions,
        requires=common,
        requires_by=requires_by,
        produces=produces,
        runner=runner,
        enabled=bool(mapping.get("enabled", True)),
        tags=_list_of_strings(mapping.get("tags"),
                              f"experiments.{experiment_id}.tags"),
        notes=str(mapping.get("notes", "")),
    )


def _detect_cycles(experiments: Mapping[str, ExperimentSpec],
                   artifacts: Mapping[str, ArtifactSpec]) -> None:
    producers: dict[str, list[str]] = {}
    for experiment in experiments.values():
        for artifact_id in experiment.produces:
            producers.setdefault(artifact_id, []).append(experiment.id)
    for artifact_id, owners in producers.items():
        if len(owners) > 1:
            raise CatalogError(
                f"artifact {artifact_id!r} has multiple producers: {owners}")
    edges: dict[str, set[str]] = {key: set() for key in experiments}
    for experiment in experiments.values():
        requirements = list(experiment.requires)
        for by_value in experiment.requires_by.values():
            for items in by_value.values():
                requirements.extend(items)
        for requirement in requirements:
            if requirement.kind != "artifact":
                continue
            if requirement.ref not in artifacts:
                raise CatalogError(
                    f"experiments.{experiment.id} requires unknown artifact "
                    f"{requirement.ref!r}")
            producer = producers.get(requirement.ref)
            if not producer:
                raise CatalogError(
                    f"artifact {requirement.ref!r} has no producer")
            if producer[0] != experiment.id:
                edges[experiment.id].add(producer[0])
    state: dict[str, int] = {}

    def visit(node: str, stack: list[str]) -> None:
        mark = state.get(node, 0)
        if mark == 1:
            cycle = " -> ".join(stack + [node])
            raise CatalogError(f"experiment dependency cycle: {cycle}")
        if mark == 2:
            return
        state[node] = 1
        for dependency in sorted(edges.get(node, ())):
            visit(dependency, stack + [node])
        state[node] = 2

    for node in sorted(experiments):
        visit(node, [])


def load_catalog(path: str | Path) -> Catalog:
    catalog_path = Path(path).resolve()
    if not catalog_path.is_file():
        raise CatalogError(f"catalog file not found: {catalog_path}")
    try:
        raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise CatalogError(f"cannot parse {catalog_path}: {error}") from error
    if not isinstance(raw, dict):
        raise CatalogError(f"{catalog_path} must contain a mapping")
    _check_keys(raw, _TOP_KEYS, "catalog")
    schema_version = _int(raw.get("schema_version", SCHEMA_VERSION),
                          "schema_version", minimum=1)
    if schema_version != SCHEMA_VERSION:
        raise CatalogError(
            f"unsupported catalog schema_version {schema_version}; "
            f"expected {SCHEMA_VERSION}")

    assets_raw = _mapping(raw.get("assets") or {}, "assets")
    artifacts_raw = _mapping(raw.get("artifacts") or {}, "artifacts")
    experiments_raw = _mapping(raw.get("experiments") or {}, "experiments")
    if not experiments_raw:
        raise CatalogError("catalog contains no experiments")

    assets = {key: _parse_asset(key, value)
              for key, value in assets_raw.items()}
    artifacts = {key: _parse_artifact(key, value, {})
                 for key, value in artifacts_raw.items()}
    experiments = {
        key: _parse_experiment(key, value, assets, artifacts)
        for key, value in experiments_raw.items()
    }
    _detect_cycles(experiments, artifacts)
    return Catalog(schema_version=schema_version, assets=assets,
                   artifacts=artifacts, experiments=experiments,
                   path=catalog_path)


__all__ = [
    "SCHEMA_VERSION",
    "ArtifactSpec",
    "AssetSpec",
    "Catalog",
    "ExperimentSpec",
    "Requirement",
    "load_catalog",
]
