"""Run configuration: seeds, experiment selection, paths and external assets.

The run file is intentionally small.  The static experiment catalog lives in
``configs/catalog.yaml``; this module only owns the things that change per
launch.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from .errors import ConfigError
from .util import expand_env_refs, expand_template, resolve_external_paths

SCHEMA_VERSION = 1

_TOP_KEYS = {"schema_version", "run", "seed", "selection", "selectors",
             "paths", "external", "options", "experiment_params"}
_RUN_KEYS = {"id", "overwrite"}
_SEED_KEYS = {"base", "count", "seeds"}
_PATH_KEYS = {"runs", "artifacts", "cache", "reports", "logs"}
_OPTION_KEYS = {"strict_checks", "require_gpu", "min_free_gb", "hash_assets",
                "stop_on_error", "overwrite", "max_jobs", "allow_dirty_git"}

_RUN_ID_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

# Defaults are relative to the repository root (``--base-dir``) and use a
# recommended ``data/`` layout.  Environment variables and run.yaml entries
# override them; see docs/assets.md for the expected asset layout.
_DEFAULT_EXTERNAL = {
    "clevrer_root": "${CLEVRER_ROOT:-data/CLEVRER}",
    "assets": "${LATENTDYNAMICS_ASSETS:-data/assets}",
    "raev2_src": "{assets}/RAEv2/src",
    "raev2_decoder_config": "{assets}/RAEv2/configs/decoder/ViTXL",
    "dinov2_hub": "{assets}/DINOv2/hub",
    "dinov2_weights": "{assets}/DINOv2/dinov2_vits14_reg4_pretrain.pth",
    "dinov3_root": "{assets}/RAE/raev2_dinov3l_k7_general_codec",
    "dinov3_weights": "{dinov3_root}/"
                      "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "siglip2_hf_cache": "{assets}/SigLIP2/hf_cache",
    "alexnet_weights": "${ALEXNET_LPIPS_WEIGHTS:-"
                       "ldclean/training/weights/alexnet.pt}",
    "natural_videos": "${NATURAL_VIDEOS:-data/natural_frames.npz}",
}

_DEFAULT_OPTIONS = {
    "strict_checks": False,
    "require_gpu": False,
    "min_free_gb": 10.0,
    "hash_assets": False,
    "stop_on_error": True,
    "overwrite": False,
    "max_jobs": 0,
    "allow_dirty_git": True,
}


@dataclass(frozen=True)
class SeedConfig:
    base: int | None
    count: int
    explicit: tuple[int, ...] = ()

    def values(self) -> tuple[int, ...]:
        if self.explicit:
            return self.explicit
        if self.base is None:
            raise ConfigError("seed.base is required when seed.seeds is empty")
        return tuple(self.base + index for index in range(self.count))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"count": self.count}
        if self.explicit:
            payload["seeds"] = list(self.explicit)
        else:
            payload["base"] = self.base
        return payload


@dataclass(frozen=True)
class PathsConfig:
    base_dir: Path
    runs: Path
    artifacts: Path
    cache: Path
    reports: Path
    logs: Path

    def all_dirs(self) -> dict[str, Path]:
        return {
            "runs": self.runs,
            "artifacts": self.artifacts,
            "cache": self.cache,
            "reports": self.reports,
            "logs": self.logs,
        }

    def to_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in self.all_dirs().items()}


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    run_id: str
    seed: SeedConfig
    selection: tuple[str, ...]
    selectors: dict[str, dict[str, tuple[str, ...]]]
    paths: PathsConfig
    external: dict[str, str]
    options: dict[str, Any]
    config_path: Path
    experiment_params: dict[str, dict[str, Any]] = field(
        repr=False, default_factory=dict)
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def run_dir(self) -> Path:
        return self.paths.runs / self.run_id

    def seeds(self) -> tuple[int, ...]:
        return self.seed.values()

    def template_values(self, selector: Mapping[str, Any] | None = None) -> dict[str, Any]:
        values: dict[str, Any] = {
            "runs": str(self.paths.runs),
            "artifacts": str(self.paths.artifacts),
            "cache": str(self.paths.cache),
            "reports": str(self.paths.reports),
            "logs": str(self.paths.logs),
            "run_dir": str(self.run_dir),
            "base_dir": str(self.paths.base_dir),
            "run_id": self.run_id,
        }
        for key, value in self.external.items():
            values[key] = value
        # ``{ext.clevrer_root}`` is attribute access in str.format, so the
        # external map is also exposed as a namespace object.
        values["ext"] = SimpleNamespace(**self.external)
        if selector:
            values.update({str(k): str(v) for k, v in selector.items()})
        return values

    def expand(self, template: str,
               selector: Mapping[str, Any] | None = None) -> str:
        return expand_template(template, self.template_values(selector))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run": {"id": self.run_id,
                    "overwrite": bool(self.options.get("overwrite", False))},
            "seed": self.seed.to_dict(),
            "seeds": list(self.seeds()),
            "selection": list(self.selection),
            "selectors": {exp: {dim: list(values)
                                 for dim, values in dims.items()}
                          for exp, dims in self.selectors.items()},
            "paths": self.paths.to_dict(),
            "external": dict(self.external),
            "options": dict(self.options),
            "experiment_params": {
                key: value for key, value in self.experiment_params.items()},
        }

    def with_run_id(self, run_id: str) -> RunConfig:
        return replace(self, run_id=run_id)


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _check_keys(mapping: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {', '.join(unknown)}")


def _as_int(value: Any, where: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where} must be >= {minimum}, got {value}")
    return value


def _as_float(value: Any, where: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ConfigError(f"{where} must be >= {minimum}, got {result}")
    return result


def _parse_seed(raw: Any) -> SeedConfig:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return SeedConfig(base=raw, count=1)
    mapping = _require_mapping(raw, "seed")
    _check_keys(mapping, _SEED_KEYS, "seed")
    explicit_raw = mapping.get("seeds")
    if explicit_raw is not None:
        if not isinstance(explicit_raw, list) or not explicit_raw:
            raise ConfigError("seed.seeds must be a non-empty list")
        explicit = tuple(_as_int(v, "seed.seeds[]") for v in explicit_raw)
        if len(set(explicit)) != len(explicit):
            raise ConfigError("seed.seeds contains duplicates")
        return SeedConfig(base=None, count=len(explicit), explicit=explicit)
    if "base" not in mapping:
        raise ConfigError("seed must contain either 'base' or 'seeds'")
    base = _as_int(mapping["base"], "seed.base")
    count = _as_int(mapping.get("count", 1), "seed.count", minimum=1)
    if count > 256:
        raise ConfigError(f"seed.count is too large ({count}); keep it <= 256")
    return SeedConfig(base=base, count=count)


def _resolve_path(value: str, base_dir: Path, where: str) -> Path:
    value = expand_env_refs(value)
    path = Path(os.path.expanduser(value))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _parse_paths(raw: Any, base_dir: Path) -> PathsConfig:
    mapping = _require_mapping(raw or {}, "paths")
    _check_keys(mapping, _PATH_KEYS, "paths")
    defaults = {key: base_dir / key for key in _PATH_KEYS}
    resolved: dict[str, Path] = {}
    for key in _PATH_KEYS:
        value = mapping.get(key, defaults[key])
        if not isinstance(value, str):
            raise ConfigError(f"paths.{key} must be a string")
        resolved[key] = _resolve_path(value, base_dir, f"paths.{key}")
    return PathsConfig(base_dir=base_dir, **resolved)


def _parse_external(raw: Any, base_dir: Path) -> dict[str, str]:
    mapping = _require_mapping(raw or {}, "external")
    merged = dict(_DEFAULT_EXTERNAL)
    merged.update({str(key): value for key, value in mapping.items()})
    try:
        resolved = resolve_external_paths(merged)
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"external paths: {error}") from error
    output: dict[str, str] = {}
    for key, value in resolved.items():
        path = Path(os.path.expanduser(value))
        if not path.is_absolute():
            path = base_dir / path
        output[key] = str(path.resolve())
    return output


def _parse_options(raw: Any) -> dict[str, Any]:
    mapping = _require_mapping(raw or {}, "options")
    _check_keys(mapping, _OPTION_KEYS, "options")
    options = dict(_DEFAULT_OPTIONS)
    options.update(mapping)
    for key in ("strict_checks", "require_gpu", "hash_assets",
                "stop_on_error", "overwrite", "allow_dirty_git"):
        if not isinstance(options[key], bool):
            raise ConfigError(f"options.{key} must be a boolean")
    options["min_free_gb"] = _as_float(options["min_free_gb"],
                                      "options.min_free_gb", minimum=0.0)
    options["max_jobs"] = _as_int(options["max_jobs"], "options.max_jobs",
                                  minimum=0)
    return options


def _parse_selection(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or any(not isinstance(v, str) for v in raw):
        raise ConfigError("selection must be a list of strings")
    cleaned = tuple(v.strip() for v in raw if v.strip())
    return cleaned


def _parse_selectors(raw: Any) -> dict[str, dict[str, tuple[str, ...]]]:
    mapping = _require_mapping(raw or {}, "selectors")
    output: dict[str, dict[str, tuple[str, ...]]] = {}
    for exp_id, dims in mapping.items():
        if not isinstance(exp_id, str):
            raise ConfigError("selectors keys must be experiment ids")
        dim_map = _require_mapping(dims, f"selectors.{exp_id}")
        parsed: dict[str, tuple[str, ...]] = {}
        for dim, values in dim_map.items():
            if not isinstance(dim, str):
                raise ConfigError(f"selectors.{exp_id} keys must be strings")
            if isinstance(values, (str, int)):
                values = [values]
            if not isinstance(values, list) or not values:
                raise ConfigError(
                    f"selectors.{exp_id}.{dim} must be a non-empty list")
            parsed[dim] = tuple(str(v) for v in values)
        output[exp_id] = parsed
    return output


def _parse_experiment_params(raw: Any) -> dict[str, dict[str, Any]]:
    mapping = _require_mapping(raw or {}, "experiment_params")
    output: dict[str, dict[str, Any]] = {}
    for experiment_id, params in mapping.items():
        if not isinstance(experiment_id, str):
            raise ConfigError("experiment_params keys must be experiment ids")
        if not isinstance(params, dict):
            raise ConfigError(
                f"experiment_params.{experiment_id} must be a mapping")
        output[experiment_id] = dict(params)
    return output


def _auto_run_id() -> str:
    from datetime import datetime

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return f"cr-{stamp}-{os.getpid() % 10000:04d}"


def _sanitize_run_id(value: str) -> str:
    cleaned = _RUN_ID_SAFE.sub("-", value).strip("-")
    if not cleaned:
        raise ConfigError(f"invalid run id {value!r}")
    return cleaned


def load_config(path: str | Path, *,
                run_id: str | None = None,
                base_dir: str | Path | None = None) -> RunConfig:
    """Load and validate a run configuration from YAML."""
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"cannot parse {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a mapping")
    _check_keys(raw, _TOP_KEYS, "config")
    schema_version = _as_int(raw.get("schema_version", SCHEMA_VERSION),
                             "schema_version", minimum=1)
    if schema_version != SCHEMA_VERSION:
        raise ConfigError(
            f"unsupported schema_version {schema_version}; "
            f"expected {SCHEMA_VERSION}")

    base = Path(base_dir).resolve() if base_dir else config_path.parent
    seed = _parse_seed(raw.get("seed"))
    selection = _parse_selection(raw.get("selection"))
    selectors = _parse_selectors(raw.get("selectors"))
    paths = _parse_paths(raw.get("paths"), base)
    external = _parse_external(raw.get("external"), base)
    options = _parse_options(raw.get("options"))
    experiment_params = _parse_experiment_params(raw.get("experiment_params"))

    run_raw = _require_mapping(raw.get("run") or {}, "run")
    _check_keys(run_raw, _RUN_KEYS, "run")
    raw_id = run_id or run_raw.get("id")
    final_id = _sanitize_run_id(str(raw_id)) if raw_id else _auto_run_id()
    if "overwrite" in run_raw:
        if not isinstance(run_raw["overwrite"], bool):
            raise ConfigError("run.overwrite must be a boolean")
        options["overwrite"] = run_raw["overwrite"]

    return RunConfig(
        schema_version=schema_version,
        run_id=final_id,
        seed=seed,
        selection=selection,
        selectors=selectors,
        paths=paths,
        external=external,
        options=options,
        config_path=config_path,
        experiment_params=experiment_params,
        raw=raw,
    )


def ensure_layout(config: RunConfig) -> None:
    """Create the output tree.  Called by the entry point before self-check."""
    for path in config.paths.all_dirs().values():
        path.mkdir(parents=True, exist_ok=True)
    config.run_dir.mkdir(parents=True, exist_ok=True)


__all__ = [
    "SCHEMA_VERSION",
    "PathsConfig",
    "RunConfig",
    "SeedConfig",
    "ensure_layout",
    "load_config",
]
