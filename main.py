#!/usr/bin/env python
"""Experiment entry point.

Typical use::

    python main.py --config configs/run.yaml
    python main.py --config configs/run.yaml --list
    python main.py --config configs/run.yaml --execute

The default is a self-check plus a plan.  ``--execute`` runs only jobs whose
prerequisites are satisfied and whose runner is implemented.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO_ROOT = ROOT

from ldclean.checks import run_self_check
from ldclean.config import ensure_layout, load_config
from ldclean.errors import CatalogError, ConfigError, PlanError
from ldclean.manifest import write_run_artifacts
from ldclean.planner import (
    build_plan,
    collect_requirements,
    expand_jobs,
    render_catalog,
)
from ldclean.runner import execute_plan


def _configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def _print(message: str = "") -> None:
    print(message, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LatentDynamics codec-idempotence experiment runner")
    parser.add_argument("--config", default=str(ROOT / "configs" / "run.yaml"),
                        help="run configuration (YAML)")
    parser.add_argument("--catalog", default=str(ROOT / "configs" / "catalog.yaml"),
                        help="experiment catalog (YAML)")
    parser.add_argument("--run-id", default=None,
                        help="override run.id; useful for repeated planning")
    parser.add_argument("--base-dir", default=str(ROOT),
                        help="base directory for relative paths in the run file")
    parser.add_argument("--list", action="store_true",
                        help="list catalog experiments and exit")
    parser.add_argument("--describe", default=None,
                        help="print one experiment's prerequisites and exit")
    parser.add_argument("--execute", action="store_true",
                        help="execute selected jobs (default: plan only)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing run directory and re-run done jobs")
    parser.add_argument("--no-write", action="store_true",
                        help="do not create or write the run directory")
    parser.add_argument("--strict", action="store_true",
                        help="treat self-check warnings as errors")
    parser.add_argument("--hash", action="store_true",
                        help="compute sha256 for file assets during self-check")
    parser.add_argument("--json", action="store_true",
                        help="print checks and plan as JSON")
    parser.add_argument("--verbose", action="store_true",
                        help="do not truncate messages")
    parser.add_argument("--fail-on-blocked", action="store_true",
                        help="return exit code 3 if any selected job is blocked")
    return parser.parse_args(argv)


def _load(args: argparse.Namespace):
    from ldclean.catalog import load_catalog
    config = load_config(args.config, run_id=args.run_id,
                         base_dir=args.base_dir)
    catalog = load_catalog(args.catalog)
    return config, catalog


def _run_dir_guard(config, *, force: bool) -> None:
    run_dir = config.run_dir
    if (run_dir.exists() and any(run_dir.iterdir())
            and not (force or config.options.get("overwrite", False))):
        raise ConfigError(
            f"run directory already exists and is not empty: {run_dir}\n"
            f"use --run-id, --force, or run.overwrite: true")


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    args = parse_args(argv)
    try:
        config, catalog = _load(args)
    except (ConfigError, CatalogError) as error:
        _print(f"configuration error: {error}")
        return 2

    if args.list:
        _print(render_catalog(catalog))
        return 0

    if args.describe:
        if args.describe not in catalog.experiments:
            _print(f"unknown experiment: {args.describe}")
            return 2
        payload = catalog.to_dict()["experiments"][args.describe]
        _print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.execute and args.no_write:
        _print("--execute needs the run directory; remove --no-write")
        return 2

    try:
        _run_dir_guard(config, force=args.force)
        if not args.no_write:
            ensure_layout(config)
    except (ConfigError, OSError) as error:
        _print(f"layout error: {error}")
        return 2

    try:
        jobs = expand_jobs(config, catalog)
    except PlanError as error:
        _print(f"plan error: {error}")
        return 2
    required_assets, required_gpu = collect_requirements(jobs)

    checks = run_self_check(
        config, catalog,
        required_asset_ids=required_assets,
        hash_assets=args.hash or bool(config.options.get("hash_assets")),
        require_gpu=bool(config.options.get("require_gpu")),
        required_gpu_gb=required_gpu,
        min_free_gb=float(config.options.get("min_free_gb", 0.0)),
        touch_paths=not args.no_write,
    )
    if not args.json:
        _print(checks.render(verbose=args.verbose))

    try:
        plan = build_plan(jobs, config, catalog, checks)
    except PlanError as error:
        _print(f"plan error: {error}")
        return 2
    if not args.json:
        _print(plan.render(verbose=args.verbose))

    if args.json:
        _print(json.dumps({
            "run_id": config.run_id,
            "checks": checks.to_dict(),
            "plan": plan.to_dict(),
        }, ensure_ascii=False, indent=2))

    if not args.no_write:
        try:
            write_run_artifacts(
                config.run_dir, config, catalog, checks, plan,
                repo_root=REPO_ROOT)
            _print(f"run directory: {config.run_dir}")
            _print(f"manifest: {config.run_dir / 'manifest.json'}")
        except OSError as error:
            _print(f"cannot write run directory: {error}")
            return 1

    if not checks.ok(strict=args.strict):
        return 1

    if args.execute:
        blocked = [job for job in plan.jobs if job.status == "blocked"]
        if blocked:
            _print(f"{len(blocked)} selected job(s) are blocked; "
                   f"nothing was executed")
            return 3
        stop_on_error = bool(config.options.get("stop_on_error", True))
        report = execute_plan(plan, config, catalog, checks,
                              stop_on_error=stop_on_error,
                              force=args.force)
        _print(f"execution: {report.counts()}")
        if report.ok():
            return 0
        return 4

    if args.fail_on_blocked and any(job.status == "blocked"
                                    for job in plan.jobs):
        return 3
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception:  # noqa: BLE001 - last-resort CLI boundary
        traceback.print_exc()
        raise SystemExit(5)
